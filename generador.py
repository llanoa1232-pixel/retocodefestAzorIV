#!/usr/bin/env python3
"""
CODEFEST AD ASTRA 2026 — generador.py

Genera resultados.jsonl (Seccion 9 de la especificacion) a partir de la base
vectorial (encoders E5-large, E5-large-instruct y BGE-M3) y un archivo de
consultas en formato JSON Lines.

Motor de recuperacion: busqueda en los tres indices FAISS combinada con BM25
y SPLADE mediante Reciprocal Rank Fusion (3 senales para documentos, 5 para
fragmentos), reordenamiento con cross-encoder, deteccion automatica de
fenomeno con boost de puntaje, agregacion de documentos por sum pooling, y
concatenacion de fragmentos adyacentes para enriquecer el contexto.

Uso:
    python generador.py
    python generador.py --consultas consultas.jsonl --base-vectorial ./base_vectorial --salida resultados.jsonl

Requisitos: pip install sentence-transformers rank_bm25 faiss-cpu openpyxl transformers wordninja
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import faiss
import openpyxl
import wordninja
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from transformers import AutoModelForMaskedLM, AutoTokenizer

# --- Limpieza de fragmentos (identica a limpiar_resultados_backup.py) -----
_URL_OR_ID_RE = re.compile(r"https?://|www\.|@|[/\\]")
_MIN_GLUED_TOKEN_LEN = 25
_MIN_REPEAT_WORDS = 6
_MAX_REPEAT_WINDOW = 60
_WHITESPACE_RUN_RE = re.compile(r"[ \t\r\n]+")
_LINE_WRAP_HYPHEN_RE = re.compile(r"(\w+) -\s*\n\s*(\w+)")


def _looks_glued(token):
    if len(token) < _MIN_GLUED_TOKEN_LEN:
        return False
    if _URL_OR_ID_RE.search(token):
        return False
    digits = sum(c.isdigit() for c in token)
    if digits > len(token) * 0.3:
        return False
    return True


def fix_glued_words(text):
    out = []
    for tok in text.split(" "):
        if _looks_glued(tok):
            segmented = wordninja.split(tok)
            if len(segmented) > 1:
                out.append(" ".join(segmented))
                continue
        out.append(tok)
    return " ".join(out)


def _collapse_one_duplicate_block(text):
    words = text.split(" ")
    n = len(words)
    max_len = min(n // 2, _MAX_REPEAT_WINDOW)
    for length in range(max_len, _MIN_REPEAT_WORDS - 1, -1):
        seen = {}
        for i in range(0, n - length + 1):
            key = tuple(words[i : i + length])
            if key in seen:
                j = seen[key]
                if j + length <= i:
                    return " ".join(words[:i] + words[i + length :]), True
            else:
                seen[key] = i
    return text, False


def collapse_duplicate_block(text, max_passes=5):
    for _ in range(max_passes):
        text, found = _collapse_one_duplicate_block(text)
        if not found:
            break
    return text


def clean_fragment_text(text):
    text = _LINE_WRAP_HYPHEN_RE.sub(r"\1\2", text)
    text = _WHITESPACE_RUN_RE.sub(" ", text).strip()
    text = fix_glued_words(text)
    text = collapse_duplicate_block(text)
    return text


def read_queries(path: Path) -> list[dict]:
    """Lee el archivo de consultas (JSON Lines) con campos query_id y query."""
    queries = []
    with open(path, encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "query_id" not in obj or "query" not in obj:
                raise ValueError(
                    f"Linea {line_num} de {path} no tiene los campos esperados "
                    f"'query_id'/'query': {obj}"
                )
            queries.append(obj)
    return queries


def main():
    parser = argparse.ArgumentParser(
        description="Genera resultados.jsonl a partir de la base vectorial y un archivo de consultas."
    )
    parser.add_argument("--consultas", default="consultas.jsonl", help="Ruta al archivo de consultas de entrada.")
    parser.add_argument("--base-vectorial", default="./base_vectorial", help="Ruta al directorio raiz de la base vectorial.")
    parser.add_argument("--salida", default="./resultados.jsonl", help="Ruta del archivo de resultados a generar.")
    args = parser.parse_args()

    BASE_VECTORIAL = Path(args.base_vectorial)
    ENTREGA_ROOT = Path(__file__).resolve().parent  # generador.py vive en la raiz de la entrega
    K_FAISS, K_RRF, RERANK_TOP, TOP_CHUNKS, TOP_DOCS = 300, 60, 100, 10, 3

    print("Cargando...")
    index_e5n = faiss.read_index(str(BASE_VECTORIAL / "encoder_e5/index.faiss"))
    index_e5i = faiss.read_index(str(BASE_VECTORIAL / "encoder_e5_instruct/index.faiss"))
    index_bge = faiss.read_index(str(BASE_VECTORIAL / "encoder_bge/index.faiss"))
    with open(BASE_VECTORIAL / "encoder_e5/metadata.jsonl", encoding="utf-8") as f:
        chunks_meta = [json.loads(l) for l in f if l.strip()]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_e5n = SentenceTransformer("intfloat/multilingual-e5-large", device=device)
    model_e5i = SentenceTransformer("intfloat/multilingual-e5-large-instruct", device=device)
    model_bge = SentenceTransformer("BAAI/bge-m3", device=device)
    reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", max_length=512)
    splade_tok = AutoTokenizer.from_pretrained("naver/splade-cocondenser-ensembledistil")
    splade_model = AutoModelForMaskedLM.from_pretrained("naver/splade-cocondenser-ensembledistil").to(device)
    splade_model.eval()

    tokenized = [c["texto"].lower().split() for c in chunks_meta]
    bm25 = BM25Okapi(tokenized)

    wb = openpyxl.load_workbook(str(ENTREGA_ROOT / "Indice_Datos_Codefest.xlsx"), data_only=True, read_only=True)
    doc_id_map = {}
    for i, row in enumerate(wb["Inventario de Archivos"].iter_rows(values_only=True)):
        if i == 0:
            continue
        if row[3] and row[4]:
            doc_id_map[row[4].lower()] = row[3]

    FEN_DESC = {
        1: "inteligencia artificial en defensa militar, drones, sistemas autónomos, capacidades estratégicas militares, ciberseguridad",
        2: "seguridad espacial, órbita baja terrestre, satélites, desechos orbitales, capacidades contraespaciales, guerra electrónica espacial",
        3: "grupos armados, control territorial, narcotráfico, dinámicas territoriales, conflicto armado, economías ilícitas, América Latina",
    }
    fen_vecs = {f: model_e5i.encode(f"Instruct: Classify this text by topic\nQuery: {d}", normalize_embeddings=True) for f, d in FEN_DESC.items()}
    FEN_INSTR = {
        1: "Given a question about artificial intelligence in military defense, retrieve relevant passages",
        2: "Given a question about space security and orbital operations, retrieve relevant passages",
        3: "Given a question about armed groups and territorial dynamics in Latin America, retrieve relevant passages",
        None: "Given a question, retrieve relevant passages that answer it",
    }
    doc_pos_index = {}
    for i, c in enumerate(chunks_meta):
        doc_pos_index[(c["doc_id"], c.get("posicion", -1))] = i

    def get_official_id(chunk):
        return doc_id_map.get(chunk.get("fuente", "").lower(), chunk["doc_id"])

    def detect_fenomeno(query):
        q_vec = model_e5i.encode(f"Instruct: Classify this question by topic\nQuery: {query}", normalize_embeddings=True)
        return max(fen_vecs.items(), key=lambda x: float(np.dot(q_vec, x[1])))[0]

    def splade_encode(text):
        with torch.no_grad():
            inputs = splade_tok(text, return_tensors="pt", truncation=True, max_length=256).to(device)
            output = splade_model(**inputs)
            return torch.max(torch.log(1 + torch.relu(output.logits)) * inputs["attention_mask"].unsqueeze(-1), dim=1).values.squeeze()

    def splade_score(q, d):
        return float(torch.dot(q, d))

    def retrieve(query):
        ef = detect_fenomeno(query)
        instr = FEN_INSTR.get(ef, FEN_INSTR[None])
        ve5n = model_e5n.encode(f"query: {query}", normalize_embeddings=True).astype(np.float32).reshape(1, -1)
        ve5i = model_e5i.encode(f"Instruct: {instr}\nQuery: {query}", normalize_embeddings=True).astype(np.float32).reshape(1, -1)
        vbge = model_bge.encode(query, normalize_embeddings=True).astype(np.float32).reshape(1, -1)
        s1, i1 = index_e5n.search(ve5n, K_FAISS); s2, i2 = index_e5i.search(ve5i, K_FAISS); s3, i3 = index_bge.search(vbge, K_FAISS)
        re5n = [(int(i), float(s)) for i, s in zip(i1[0], s1[0]) if i >= 0]
        re5i = [(int(i), float(s)) for i, s in zip(i2[0], s2[0]) if i >= 0]
        rbge = [(int(i), float(s)) for i, s in zip(i3[0], s3[0]) if i >= 0]
        bm25_s = bm25.get_scores(query.lower().split())
        top_bm = np.argsort(bm25_s)[::-1][:K_FAISS]
        rbm25 = [(int(i), float(bm25_s[i])) for i in top_bm if bm25_s[i] > 0]
        rrf_d = {}
        for r in [re5n, rbge, rbm25]:
            for rank, (idx, _) in enumerate(r, 1): rrf_d[idx] = rrf_d.get(idx, 0) + 1.0 / (K_RRF + rank)
        fused_d = sorted(rrf_d.items(), key=lambda x: x[1], reverse=True)
        pool = set(idx for idx, _ in fused_d[:500])
        qs = splade_encode(query)
        spl_r = sorted([(idx, splade_score(qs, splade_encode(chunks_meta[idx]["texto"][:256]))) for idx in pool], key=lambda x: x[1], reverse=True)
        rrf_f = {}
        for r in [re5n, re5i, rbge, rbm25, spl_r]:
            for rank, (idx, _) in enumerate(r, 1): rrf_f[idx] = rrf_f.get(idx, 0) + 1.0 / (K_RRF + rank)
        fused_f = sorted(rrf_f.items(), key=lambda x: x[1], reverse=True)

        def dedup(fused):
            seen = set(); result = []
            for idx, score in fused:
                tk = chunks_meta[idx]["texto"][:200].lower()
                if tk not in seen: seen.add(tk); result.append((idx, score))
            return result

        dd = dedup(fused_d); df = dedup(fused_f)
        cf = df[:RERANK_TOP]
        if cf:
            pairs = [(query, chunks_meta[idx]["texto"]) for idx, _ in cf]
            ces = reranker.predict(pairs)
            ff = [(idx, float(ce)) for (idx, _), ce in sorted(zip(cf, ces), key=lambda x: x[1], reverse=True)]
        else: ff = df
        cd = dd[:RERANK_TOP]
        if cd:
            pairs = [(query, chunks_meta[idx]["texto"]) for idx, _ in cd]
            ced = reranker.predict(pairs)
            fd = [(idx, float(ce)) for (idx, _), ce in sorted(zip(cd, ced), key=lambda x: x[1], reverse=True)]
        else: fd = dd
        ds = {}; dc = {}
        for idx, score in fd:
            chunk = chunks_meta[idx]; did = get_official_id(chunk); fen = chunk.get("fenomeno")
            b = score * 1.5 if ef and fen == ef else score
            if did not in ds: ds[did] = 0.0; dc[did] = chunk
            ds[did] += b
        sd = sorted(ds.items(), key=lambda x: x[1], reverse=True)
        seen_dc = set(); documents = []
        for did, score in sd:
            ck = dc[did]["texto"][:500].lower()
            if ck not in seen_dc: seen_dc.add(ck); documents.append({"rank": len(documents) + 1, "doc_id": did})
            if len(documents) == TOP_DOCS: break
        while len(documents) < TOP_DOCS:
            for did, _ in sd:
                if did not in [d["doc_id"] for d in documents]:
                    documents.append({"rank": len(documents) + 1, "doc_id": did}); break
            else: break
        fragments = []; seen_f = set()
        for idx, score in ff:
            if len(fragments) >= TOP_CHUNKS: break
            chunk = chunks_meta[idx]; text = chunk["texto"]; pos = chunk.get("posicion", -1); di = chunk["doc_id"]
            if len(text.split()) < 200 and pos >= 0:
                ni = doc_pos_index.get((di, pos + 1))
                if ni:
                    c2 = text + " " + chunks_meta[ni]["texto"]
                    if len(c2.split()) <= 250: text = c2
                if len(text.split()) < 200 and pos > 0:
                    pi = doc_pos_index.get((di, pos - 1))
                    if pi:
                        c2 = chunks_meta[pi]["texto"] + " " + text
                        if len(c2.split()) <= 250: text = c2
            text = clean_fragment_text(text)
            words = text.split()
            if len(words) > 250:
                text = " ".join(words[:250])
                lp = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
                if lp > len(text) * 0.5: text = text[:lp + 1]
            fk = text[:200].lower()
            if fk in seen_f: continue
            seen_f.add(fk)
            fragments.append({"rank": len(fragments) + 1, "chunk_id": chunk["chunk_id"], "doc_id": get_official_id(chunk), "text": text})
        return {"documents": documents, "fragments": fragments}

    queries = read_queries(Path(args.consultas))
    if len(queries) != 50:
        print(f"ADVERTENCIA: se esperaban 50 consultas y se leyeron {len(queries)}.")

    print("Generando resultados...")
    res = []
    for q in queries:
        result = retrieve(q["query"])
        res.append({"query_id": q["query_id"], "documents": result["documents"], "fragments": result["fragments"]})
        print(f"  {q['query_id']} done")

    out_path = Path(args.salida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for e in res:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"\nResultados generados: {len(res)} queries -> {out_path}")


if __name__ == "__main__":
    main()
