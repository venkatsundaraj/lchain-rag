import json, random, sys
from pathlib import Path
from pypdf import PdfReader
from openai import OpenAI
from app.config import settings
from app.vidore.loader import Catalog, RUNS
from app.vidore.retriever import load_eval_queries, PDF_DIR

GEN = Path("vidore_gen"); GEN.mkdir(exist_ok=True)
SOURCE_RUN = "rrf_v0_pypdf_chunks+bm25_page+colsmol_page"
GEN_MODEL, K, SEED, MAX_CHARS = "gpt-4o-mini", 5, 13, 6000
SAMPLE = GEN / "b0_sample.json"

PROMPT = """Answer the question using only the pages below. Cite pages as [p<id>].
If the pages do not contain the answer, reply exactly: NOT IN CONTEXT.

{ctx}

Question: {q}"""

def bucket(q):
    t = set(q.get("content_type") or [])
    if "Chart" in t: return "chart"
    if "Table" in t: return "table"
    if t <= {"Text", "Other"}: return "text"
    return "other"

def page_text(cat):
    out = {}
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        for i, p in enumerate(PdfReader(pdf).pages):
            cid = cat.corpus_id_of(pdf.name, i)
            if cid: out[cid] = p.extract_text() or ""
    return out

def sample(cat):
    assert not SAMPLE.exists(), "sample is frozen"
    qids, _ = load_eval_queries(cat)
    by = {}
    for q in qids: by.setdefault(bucket(cat.queries[q]), []).append(q)
    rng = random.Random(SEED)
    pick = rng.sample(by["chart"], 10) + rng.sample(by["table"], 10) + rng.sample(by["text"], 10)
    SAMPLE.write_text(json.dumps(pick, indent=1))
    print({b: len(v) for b, v in by.items()}, "-> sampled", len(pick))

def generate(cat):
    out = GEN / f"b0_answers_{GEN_MODEL}.jsonl"
    assert not out.exists(), "answers are frozen"
    qids = json.loads(SAMPLE.read_text())
    ranked = {r["query_id"]: r["ranked"] for r in
              map(json.loads, (RUNS / f"{SOURCE_RUN}.jsonl").read_text().splitlines()) if r}
    text, client, rows = page_text(cat), OpenAI(api_key=settings.OPENAI_API_KEY), []
    for q in qids:
        cids = ranked[q][:K]
        ctx = "\n\n".join(f"[p{c}]\n{text.get(c, '')[:MAX_CHARS]}" for c in cids)
        r = client.chat.completions.create(model=GEN_MODEL, temperature=0, messages=[
            {"role": "user", "content": PROMPT.format(ctx=ctx, q=cat.queries[q]["query"])}])
        rows.append({"query_id": q, "bucket": bucket(cat.queries[q]), "pages": cids,
                     "gold_in_context": [c for c in cids if c in cat.qrels.get(q, {})],
                     "answer": r.choices[0].message.content,
                     "config": {"model": GEN_MODEL, "k": K, "max_chars": MAX_CHARS, "source": SOURCE_RUN}})
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    sheet = [{"query_id": r["query_id"], "bucket": r["bucket"],
              "question": cat.queries[r["query_id"]]["query"],
              "reference": cat.queries[r["query_id"]]["answer"],
              "answer": r["answer"], "human": "", "note": ""} for r in rows]
    (GEN / "b0_labels.json").write_text(json.dumps(sheet, indent=1, ensure_ascii=False))
    print("wrote", out, "and vidore_gen/b0_labels.json")


def b1(cat):
    out = GEN / f"b1_answers_{GEN_MODEL}.jsonl"
    assert not out.exists(), "answers are frozen"
    qids, _ = load_eval_queries(cat)
    ranked = {r["query_id"]: r["ranked"] for r in
              map(json.loads, (RUNS / f"{SOURCE_RUN}.jsonl").read_text().splitlines()) if r}
    text, client, rows = page_text(cat), OpenAI(api_key=settings.OPENAI_API_KEY), []
    for i, q in enumerate(qids, 1):
        cids = ranked[q][:K]
        ctx = "\n\n".join(f"[p{c}]\n{text.get(c, '')[:MAX_CHARS]}" for c in cids)
        r = client.chat.completions.create(model=GEN_MODEL, temperature=0, messages=[
            {"role": "user", "content": PROMPT.format(ctx=ctx, q=cat.queries[q]["query"])}])
        rows.append({"query_id": q, "bucket": bucket(cat.queries[q]), "question": cat.queries[q]["query"],
                     "pages": cids, "gold_in_context": [c for c in cids if c in cat.qrels.get(q, {})],
                     "answer": r.choices[0].message.content,
                     "config": {"model": GEN_MODEL, "k": K, "max_chars": MAX_CHARS, "source": SOURCE_RUN}})
        if i % 50 == 0: print(f"  {i}/{len(qids)}")
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print("wrote", out, len(rows))

    
if __name__ == "__main__":
    cat = Catalog.load()
    {"sample": sample, "generate": generate, "b1":b1}[sys.argv[1]](cat)