# app/vidore/label_facts.py
import json
from pathlib import Path

P = Path("vidore_gen/b0_labels.json")
FACTS = json.loads(Path("vidore_gen/b0_facts.json").read_text())
rows = json.loads(P.read_text())

def derive(r):
    if r["answer"].strip().startswith("NOT IN CONTEXT"): return "refused"
    if r["contradiction"] or r["present"] == 0: return "incorrect"
    return "correct" if r["present"] == len(r["facts"]) else "partial"

for r in rows:
    r.setdefault("human_v1", r["human"])
    if "present" in r: continue
    if r["answer"].strip().startswith("NOT IN CONTEXT"):
        r.update(facts=[], present=0, contradiction=False)
    else:
        facts = FACTS[r["query_id"]]
        print("=" * 80, f"\n[{r['query_id']} · {r['bucket']}] {r['question']}\n")
        print("ANSWER:\n" + r["answer"] + "\n")
        for i, f in enumerate(facts, 1): print(f"  {i}. {f}")
        present = int(input(f"\nhow many of {len(facts)} facts are in the answer? "))
        contra = input("does the answer contradict any fact? [y/n] ").strip().lower() == "y"
        r.update(facts=facts, present=present, contradiction=contra)
        note = input(f"note (enter keeps '{r['note']}'): ").strip()
        if note: r["note"] = note
    r["human"] = derive(r)
    P.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
print("done")