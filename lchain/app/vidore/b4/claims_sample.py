

import json, re, random
from pathlib import Path
from collections import Counter
import glob



GEN = Path('vidore_gen')
JUDGE = glob.glob(str(GEN / "b1b_answers_gpt-4o-mini__judge_*_r[123].jsonl"))
assert len(JUDGE), JUDGE

FINAL = GEN / "b1b_answers_gpt-4o-mini_final.json"
ANSWER = GEN / "b1b_answers_gpt-4o-mini.jsonl"

OUT = GEN / "b4_claims_todo.json"
SEED = 21
PICK = {"contradicted": 12, "correct": 9, "partial": 9}


votes = Counter()
for p in JUDGE:
    for r in map(json.loads, Path(p).read_text().splitlines()):
        if r.get("judge_contradiction"):             
            votes[str(r["query_id"])] += 1

print(votes[:2])

rows = {r["query_id"]:r for r in map(json.loads, ANSWER.read_text().splitlines()) if r}
final = json.loads(FINAL.read_text())
b0 = set(json.loads((GEN / "b0_sample.json").read_text())) 


def group(q):
    label = final[str(q)]
    if label == "incorrect" and votes[str(q)] >= 2: return "contradicted"
    if label in ("correct", "partial"): return label
    return None 


def split(answer):
    parts = []
    for line in answer.splitlines():
        line = line.strip(" -*•\t")
        parts += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", line) if len(s.strip()) > 15]
    return parts

pool = {g:sorted(q for q in rows if q not in b0 and group(q) == g) for g in PICK}
rng = random.Random(SEED)
picked = [(g, q) for g, n in PICK.items() for q in rng.sample(pool[g], min(n, len(pool[g])))]


todo = []

for g, q in picked:
    for i, s in enumerate(split(rows[q]["answer"])):
        todo.append({"claim_id": f"{q}_{i}", "query_id": q, "group": g, "bucket": rows[q]["bucket"],
                     "pages": rows[q]["pages"], "sentence": s,
                     "claim": None, "label": None, "page": None, "quote": None, "evidence_in": None})

OUT.write_text(json.dumps(todo, indent=1, ensure_ascii=False))
print({g: sum(1 for x in picked if x[0] == g) for g in PICK}, "answers ->", len(todo), "sentences ->", OUT)
