"""B4 step 1d: more natural contradicted claims. Takes every contradicted-group B1b answer not yet
picked and splits it into sentences, like claims_sample.py.

usage: python -m app.vidore.b4.claims_more   -> vidore_gen/b4_claims_todo_more.json
"""
import glob, json, re
from collections import Counter
from pathlib import Path

GEN = Path("vidore_gen")
ANSWERS = GEN / "b1b_answers_gpt-4o-mini.jsonl"
FINAL = GEN / "b1b_answers_gpt-4o-mini_final.json"
DONE = GEN / "b4_claims_todo.json"
OUT = GEN / "b4_claims_todo_more.json"

JUDGE = sorted(glob.glob(str(GEN / "b1b_answers_gpt-4o-mini__judge_*_r[123].jsonl")))
assert len(JUDGE) == 3, JUDGE
votes = Counter()
for p in JUDGE:
    for r in map(json.loads, Path(p).read_text().splitlines()):
        if r.get("judge_contradiction"): votes[str(r["query_id"])] += 1

rows = {str(r["query_id"]): r for r in map(json.loads, ANSWERS.read_text().splitlines()) if r}
final = json.loads(FINAL.read_text())
b0 = {str(x) for x in json.loads((GEN / "b0_sample.json").read_text())}
picked = {str(c["query_id"]) for c in json.loads(DONE.read_text())}

pool = sorted(q for q in rows if q not in b0 and q not in picked
              and final.get(q) == "incorrect" and votes[q] >= 2)

def split(answer):
    parts = []
    for line in answer.splitlines():
        line = line.strip(" -*•\t")
        parts += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", line) if len(s.strip()) > 15]
    return parts

todo = [{"claim_id": f"{q}_{i}", "query_id": rows[q]["query_id"], "group": "contradicted",
         "bucket": rows[q]["bucket"], "pages": rows[q]["pages"], "sentence": s,
         "claim": None, "label": None, "page": None, "quote": None, "evidence_in": None}
        for q in pool for i, s in enumerate(split(rows[q]["answer"]))]
OUT.write_text(json.dumps(todo, indent=1, ensure_ascii=False))
print(len(pool), "answers ->", len(todo), "sentences ->", OUT)