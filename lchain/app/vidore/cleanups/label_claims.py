"""B4 step 1b: label candidate claims by hand, with evidence suggestions (no model).

usage (pass cat as gen.py builds it):
  main(cat)                                   first pass: todo -> b4_claims_human_v1.json
  main(cat, todo=V2, out=V2, redo=[ids])      relabel chosen rows inside v2
  main(cat, todo=GEN/"b4_claims_todo_more.json", out=GEN/"b4_claims_human_more.json")   extra answers
Prompts:
  claim     : Enter keeps the shown text; type a rewrite (keep what the answer said); 'skip' = not a claim
  label     : s supported / c contradicted / n no_evidence (judged against the 5 pages)
  evidence  : 1-3 picks a suggested passage; m = type page + quote; img = only visible in the image (then page)
Resumable; saves after every claim.
"""
import json, re
from pathlib import Path
from app.vidore.gen import GEN, page_text
from app.vidore.loader import Catalog

TODO = GEN / "b4_claims_todo.json"
OUT = GEN / "b4_claims_human_v1.json"
V2 = GEN / "b4_claims_human_v2.json"
LABELS = {"s": "supported", "c": "contradicted", "n": "no_evidence"}
STOP = set("the a an of in to and or for on by with is are was were be as at from that this it its "
           "which their than more most also has have had".split())
NUM = re.compile(r"\d+(?:[.,]\d+)?")

def norm(t): return re.sub(r"\s+", " ", t).strip().lower()
def words(t): return {w for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in STOP}
def nums(t): return {n.replace(",", ".") for n in NUM.findall(t)}
def clean_input(t): return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", t).strip()

def passages(page_txt, size=3):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", page_txt) if len(s.strip()) > 20]
    return [" ".join(sents[i:i + size]) for i in range(0, len(sents), 2)] or [page_txt[:400]]

def suggest(claim, pages, text, k=3):
    cn, cw = nums(claim), words(claim)
    scored = [(3 * len(cn & nums(psg)) + len(cw & words(psg)), p, psg)
              for p in pages for psg in passages(text.get(p, ""))]
    return sorted([s for s in scored if s[0]], key=lambda x: -x[0])[:k]

def ask(c, text, cat):
    print("\n" + "=" * 70, f"\n{c['claim_id']}  [{c['bucket']}]  Q: {cat.queries[c['query_id']]['query']}")
    print(f"SENTENCE: {c['sentence']}")
    if c.get("claim"): print(f"CURRENT CLAIM: {c['claim']}  ({c['label']})")
    shown = c.get("claim") or c["sentence"]
    claim = clean_input(input("claim> "))
    if claim == "skip":
        c.update(label="skip", claim=None, page=None, quote=None, evidence_in=None); return c
    c["claim"] = claim or shown
    c.update(page=None, quote=None, evidence_in=None)
    sug = suggest(c["claim"], c["pages"], text)
    for i, (s, p, psg) in enumerate(sug, 1):
        print(f"  [{i}] p{p} (score {s}): {psg[:300]}")
    while (l := clean_input(input("label s/c/n> "))) not in LABELS: pass
    c["label"] = LABELS[l]
    if l == "n": return c
    while True:
        e = clean_input(input("evidence 1-3 / m / img> "))
        if e == "img":
            while (p := clean_input(input("  page> "))) not in c["pages"]: print("  not one of", c["pages"])
            c.update(page=p, evidence_in="image_only"); return c
        if e.isdigit() and 1 <= int(e) <= len(sug):
            _, p, psg = sug[int(e) - 1]
            q = clean_input(input("  trim quote (Enter = whole passage)> ")) or psg
            if norm(q) in norm(text[p]): c.update(page=p, quote=q, evidence_in="text"); return c
            print("  trimmed quote not in page text; retry")
        if e == "m":
            p, q = clean_input(input("  page> ")), clean_input(input("  quote> "))
            if p in c["pages"] and norm(q) in norm(text.get(p, "")):
                c.update(page=p, quote=q, evidence_in="text"); return c
            print("  page not in the 5, or quote not in its text")

def main(cat, todo=TODO, out=OUT, redo=()):
    text = page_text(cat)
    items = json.loads(Path(todo).read_text())
    done = {c["claim_id"]: c for c in json.loads(Path(out).read_text())} if Path(out).exists() else {}
    redo = set(redo)
    for c in items:
        if c["claim_id"] in done and c["claim_id"] not in redo: continue
        done[c["claim_id"]] = ask(dict(c), text, cat)
        Path(out).write_text(json.dumps(list(done.values()), indent=1, ensure_ascii=False))
    print("done:", len(done))


if __name__ == "__main__":
    cat = Catalog.load()
#     main(cat, todo=V2, out=V2, redo=[
#     "22_1",
#     "22_2",
#     "22_4",
#     "22_5",
#     "202_0",
#     "64_0",
#     "134_0",
#     "296_3",
#     "179_0",
#     "106_1",
#     "210_0",
#     "225_0",
#     "142_2",
#     "1822_2",
#     "290_0",
#     "290_1",
#     "288_1",
#     "31_0"
# ])

    main(cat, todo=GEN/"b4_claims_todo_more.json", out=GEN/"b4_claims_human_more.json")