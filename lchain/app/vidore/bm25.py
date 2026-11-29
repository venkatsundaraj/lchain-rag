"""BM25 over per-page pypdf text.  python -m app.vidore.bm25"""
import json, re
from pathlib import Path
from rank_bm25 import BM25Okapi
from pypdf import PdfReader
from app.vidore.loader import Catalog, score_run, print_report, save_run, RUNS
from app.vidore.retriever import load_eval_queries, PDF_DIR

K = 20
tok = lambda s: re.findall(r"\w+", s.lower())
STOP = set("the a an of in on at to for and or is are was were be by with from as that this what which how many much does do did during per between into than it its their there these those".split())
tok = lambda s: [w for w in re.findall(r"\w+", s.lower()) if w not in STOP and len(w) > 2]
MIN_TOKENS = 30

if __name__ == "__main__":
    cat = Catalog.load()
    ids, texts = [], []
    
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        for i, p in enumerate(PdfReader(pdf).pages):
            cid = cat.corpus_id_of(pdf.name, i)
            t = tok(p.extract_text() or "")
            if cid and len(t) >= MIN_TOKENS:
                ids.append(cid); texts.append(t)
    print(f"{len(ids)} pages indexed")
    bm = BM25Okapi(texts)
    qids, _ = load_eval_queries(cat)
    rows = []
    for q in qids:
        s = bm.get_scores(tok(cat.queries[q]["query"]))
        top = sorted(range(len(ids)), key=lambda j: -s[j])[:K]
        rows.append({"query_id": q, "ranked": [ids[j] for j in top]})
    (RUNS / "bm25_page.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    res = score_run(rows, cat, config={"name": "bm25_page", "retriever": "bm25", "unit": "page", "k": K})
    print_report(res); print("saved:", save_run(res, "bm25_page"))