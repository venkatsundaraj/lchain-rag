"""Cross-encoder rerank of a saved run.  python -m app.vidore.rerank rrf_v0_pypdf_chunks+bm25_page"""
import json, sys
from pypdf import PdfReader
from sentence_transformers import CrossEncoder        # pip install sentence-transformers
from app.vidore.loader import Catalog, score_run, print_report, save_run, RUNS
from app.vidore.retriever import PDF_DIR, load_eval_queries
from app.vidore.fuse import load

MODEL, TOP, WIN, STEP = "BAAI/bge-reranker-base", 20, 1000, 800

def page_texts(cat):
    out = {}
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        for i, p in enumerate(PdfReader(pdf).pages):
            cid = cat.corpus_id_of(pdf.name, i)
            if cid: out[cid] = p.extract_text() or ""
    return out

def windows(t): return [t[i:i+WIN] for i in range(0, max(len(t) - WIN, 0) + 1, STEP)] or [""]

if __name__ == "__main__":
    src = sys.argv[1]
    cat, run = Catalog.load(), load(src)
    texts, ce = page_texts(cat), CrossEncoder(MODEL, max_length=512, device="cpu")
    qids, _ = load_eval_queries(cat)
    rows = []
    for n, q in enumerate(qids, 1):
        cands = run[q][:TOP]; query = cat.queries[q]["query"]
        pairs, owner = [], []
        for cid in cands:
            for w in windows(texts.get(cid, "")):
                pairs.append((query, w)); owner.append(cid)
        scores = ce.predict(pairs, batch_size=32)
        best = {}
        for cid, s in zip(owner, scores): best[cid] = max(best.get(cid, -1e9), float(s))
        rows.append({"query_id": q, "ranked": sorted(cands, key=lambda c: -best[c])})
        if n % 50 == 0: print(f"  {n}/{len(qids)}")
    name = f"rerank_{src}"
    (RUNS / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    res = score_run(rows, cat, config={"name": name, "retriever": "rerank", "source": src, "model": MODEL, "top": TOP, "window": WIN})
    print_report(res); print("saved:", save_run(res, name))