import json, re
from collections import Counter
from pathlib import Path

G = Path("vidore_gen")
ABSTAIN = re.compile(r"not (explicitly )?(provided|detailed|mentioned|specified|available|included|stated)"
                     r"|do(es)? not (contain|provide|mention|specify|include|detail|state)"
                     r"|\bmissing\b|no (specific )?(information|data)", re.I)

def load(p): return {r["query_id"]: r for r in map(json.loads, Path(p).read_text().splitlines()) if r}

for name in ["b1", "b1b"]:
    ans = load(G / f"{name}_answers_gpt-4o-mini.jsonl")
    runs = [load(p) for p in sorted(G.glob(f"{name}_answers_gpt-4o-mini__judge_*_r[123].jsonl"))]
    assert len(runs) == 3, (name, len(runs))
    c = Counter()
    for q in ans:
        labels = Counter(r[q]["judge_label"] for r in runs)
        label, n = labels.most_common(1)[0]
        if label != "incorrect" or n < 2: continue
        contra = sum(bool(r[q].get("judge_contradiction")) for r in runs) >= 2
        zero = sorted(r[q].get("judge_present", 0) for r in runs)[1] == 0
        if contra:                                  c["contradicted (false statement)"] += 1
        elif zero and ABSTAIN.search(ans[q]["answer"]): c["abstained in prose"] += 1
        elif zero:                                  c["zero facts, off-target"] += 1
        else:                                       c["other"] += 1
    print(f"\n{name}: incorrect = {sum(c.values())}")
    for k, v in c.most_common(): print(f"  {k:<32} {v:>4}  ({v / len(ans):.1%} of 318)")