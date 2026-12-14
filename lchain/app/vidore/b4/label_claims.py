"""B4 step 1b: label candidate claims by hand, with evidence suggestions (no model).

usage: python -m app.vidore.b4.label_claims
For each sentence the script shows the 3 passages from the answer's 5 pages that share the most
numbers and words with it. You still decide everything:
  claim     : Enter keeps the sentence; type a rewritten self-contained claim; 'skip' = not a claim
  label     : s supported / c contradicted / n no_evidence (judged against the 5 pages)
  evidence  : 1-3 picks a suggested passage as (page, quote); m = type page + quote yourself;
              img = evidence only visible in the page image
Resumable; saves after every claim.
"""
import json, re
from pathlib import Path
from app.vidore.gen import GEN, page_text
from app.vidore.loader import Catalog

TODO = GEN / "b4_claims_todo.json"
OUT = GEN / "b4_claims_human_v1.json"
LABELS = {"s": "supported", "c": "contradicted", "n": "no_evidence"}
STOP = set("the a an of in to and or for on by with is are was were be as at from that this it its "
           "which their than more most also has have had".split())
NUM = re.compile(r"\d+(?:[.,]\d+)?")

def norm(t): return re.sub(r"\s+", " ", t).strip().lower()
def words(t): return {w for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in STOP}
def nums(t): return {n.replace(",", ".") for n in NUM.findall(t)}

def passages(page_txt, size=3):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", page_txt) if len(s.strip()) > 20]
    return [" ".join(sents[i:i + size]) for i in range(0, len(sents), 2)] or [page_txt[:400]]

def suggest(claim, pages, text, k=3):
    cn, cw = nums(claim), words(claim)
    scored = []
    for p in pages:
        for psg in passages(text.get(p, "")):
            s = 3 * len(cn & nums(psg)) + len(cw & words(psg))
            if s: scored.append((s, p, psg))
    return sorted(scored, key=lambda x: -x[0])[:k]

def main(cat):
    text = page_text(cat)
    todo = json.loads(TODO.read_text())
    done = {c["claim_id"]: c for c in json.loads(OUT.read_text())} if OUT.exists() else {}
    print(f"{len(done)}/{len(todo)} done")
    for c in todo:
        if c["claim_id"] in done: continue
        print("\n" + "=" * 70, f"\n{c['claim_id']}  [{c['bucket']}]  Q: {cat.queries[c['query_id']]['query']}")
        print(f"SENTENCE: {c['sentence']}")
        claim = input("claim> ").strip()
        if claim == "skip":
            c["label"] = "skip"; done[c["claim_id"]] = c; save(done); continue
        c["claim"] = claim or c["sentence"]
        sug = suggest(c["claim"], c["pages"], text)
        for i, (s, p, psg) in enumerate(sug, 1):
            print(f"  [{i}] p{p} (score {s}): {psg[:300]}")
        while (l := input("label s/c/n> ").strip()) not in LABELS: pass
        c["label"] = LABELS[l]
        if l in "sc":
            while True:
                e = input("evidence 1-3 / m / img> ").strip()
                if e == "img": c["evidence_in"] = "image_only"; break
                if e.isdigit() and 1 <= int(e) <= len(sug):
                    _, p, psg = sug[int(e) - 1]
                    q = input("  trim quote (Enter = whole passage)> ").strip() or psg
                    if norm(q) in norm(text[p]): c["page"], c["quote"], c["evidence_in"] = p, q, "text"; break
                    print("  trimmed quote not in page text; retry")
                if e == "m":
                    p = input("  page> ").strip()
                    q = input("  quote> ").strip()
                    if p in c["pages"] and norm(q) in norm(text.get(p, "")):
                        c["page"], c["quote"], c["evidence_in"] = p, q, "text"; break
                    print("  page not in the 5, or quote not in its text")
        done[c["claim_id"]] = c; save(done)
    print("done:", len(done))

def save(done): OUT.write_text(json.dumps(list(done.values()), indent=1, ensure_ascii=False))

if __name__ =="__main__":
    cat = Catalog.load()
    main(cat)