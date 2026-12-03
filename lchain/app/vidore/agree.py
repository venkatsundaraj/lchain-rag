import json
from collections import Counter
from pathlib import Path

GEN = Path("vidore_gen")
H = {r["query_id"]: r for r in json.loads((GEN / "b0_labels.json").read_text())}
J = {r["query_id"]: r for r in map(json.loads, next(GEN.glob("b0_judge_*.jsonl")).read_text().splitlines())}
assert all(H[q]["human"] for q in H), "finish human labels first"

L = ["correct", "partial", "incorrect", "refused"]
pairs = [(H[q]["human"], J[q]["judge_label"]) for q in H]
print(f"label agreement: {sum(h == j for h, j in pairs)}/30")
print(f"DANGER judge correct, human incorrect: {sum(h == 'incorrect' and j == 'correct' for h, j in pairs)}")
print(f"judge correct, human partial: {sum(h == 'partial' and j == 'correct' for h, j in pairs)}")
print("\nhuman ↓ / judge →  " + "  ".join(f"{l[:4]:>5}" for l in L))
c = Counter(pairs)
for h in L: print(f"{h:>17}  " + "  ".join(f"{c[(h, j)]:>5}" for j in L))
print("\ndisagreements:")
for q in H:
    h, j = H[q], J[q]
    if h["human"] != j["judge_label"]:
        print(f"  {q:>5} human {h['human']:<9} ({h.get('present')}/{len(h.get('facts', []))}) "
              f"judge {j['judge_label']:<9} ({j.get('judge_present')}) | {h['note']}")
assist = sum(H[q].get("assist_label") == J[q]["judge_label"] for q in H if "assist_label" in H[q])
print(f"\nside check, model-assisted vs judge: {assist}/25")