import json, random, sys
from pathlib import Path
from pypdf import PdfReader
from openai import OpenAI
from app.config import settings
from app.vidore.loader import Catalog, RUNS
import base64
from app.vidore.loader import DATA
from app.vidore.retriever import load_eval_queries, PDF_DIR

GEN = Path("vidore_gen"); GEN.mkdir(exist_ok=True)
SOURCE_RUN = "rrf_v0_pypdf_chunks+bm25_page+colsmol_page"
GEN_MODEL, K, SEED, MAX_CHARS = "gpt-4o-mini", 5, 13, 6000
SAMPLE = GEN / "b0_sample.json"

PROMPT = """Answer the question using only the pages below. Cite pages as [p<id>].
If the pages do not contain the answer, reply exactly: NOT IN CONTEXT.

{ctx}

Question: {q}"""


PROMPT_B1B = """Answer the question using only the pages below. Cite pages as [p<id>].
If the pages answer only part of the question, give that part and say what is missing.
Reply exactly NOT IN CONTEXT only if the pages contain nothing relevant to the question.

{ctx}

Question: {q}"""

def bucket(q):
    t = set(q.get("content_type") or [])
    if "Chart" in t: return "chart"
    if "Table" in t: return "table"
    if t <= {"Text", "Other"}: return "text"
    return "other"



def img_part(cid):
    b = base64.b64encode((DATA / "pages" / f"{cid}.png").read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}", "detail": "high"}}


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


def generate_all(cat, name, prompt, images=False, only=None):
    out = GEN / f"{name}_answers_{GEN_MODEL}.jsonl"
    done = {json.loads(l)["query_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    qids, _ = load_eval_queries(cat)
    if only: qids = [q for q in qids if q in only]
    assert len(done) < len(qids), "answers complete and frozen"
    print(f"{len(done)} already done, {len(qids) - len(done)} to go")
    ranked = {r["query_id"]: r["ranked"] for r in
              map(json.loads, (RUNS / f"{SOURCE_RUN}.jsonl").read_text().splitlines()) if r}
    text, client = page_text(cat), OpenAI(api_key=settings.OPENAI_API_KEY)
    with out.open("a") as f:
        for i, q in enumerate(qids, 1):
            if q in done: continue
            cids = ranked[q][:K]
            ctx = "\n\n".join(f"[p{c}]\n{text.get(c, '')[:MAX_CHARS]}" for c in cids)
            text_part = prompt.format(ctx=ctx, q=cat.queries[q]["query"])
            if images:
                text_part += "\n\nThe page images below are in this order: " + ", ".join(f"p{c}" for c in cids)
                content = [{"type": "text", "text": text_part}] + [img_part(c) for c in cids]
            else:
                content = text_part
            r = client.chat.completions.create(model=GEN_MODEL, temperature=0,
                                               messages=[{"role": "user", "content": content}])
            row = {"query_id": q, "bucket": bucket(cat.queries[q]), "question": cat.queries[q]["query"],
                   "pages": cids, "gold_in_context": [c for c in cids if c in cat.qrels.get(q, {})],
                   "answer": r.choices[0].message.content,
                   "config": {"model": GEN_MODEL, "k": K, "max_chars": MAX_CHARS,
                              "source": SOURCE_RUN, "prompt": name, "images": images}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if i % 50 == 0: print(f"  {i}/{len(qids)}")
    print("done:", out)




def b1(cat):  generate_all(cat, "b1", PROMPT)
def b1b(cat): generate_all(cat, "b1b", PROMPT_B1B)
def b2(cat): generate_all(cat, "b2", PROMPT_B1B, images=True)
    
def b2diag(cat):
    only = set(json.loads((GEN / "b2diag_qids.json").read_text()))
    generate_all(cat, "b2diag", PROMPT_B1B, images=True, only=only)
    
if __name__ == "__main__":
    cat = Catalog.load()
    {"sample": sample, "generate": generate, "b1":b1, "b1b":b1b, "b2":b2, "b2diag":b2diag}[sys.argv[1]](cat)