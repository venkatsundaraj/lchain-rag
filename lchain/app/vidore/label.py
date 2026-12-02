# app/vidore/label.py
import json
from pathlib import Path

P = Path("vidore_gen/b0_labels.json")
KEYS = {"c": "correct", "p": "partial", "i": "incorrect", "r": "refused"}
rows = json.loads(P.read_text())
todo = [r for r in rows if not r["human"]]
print(f"{len(rows) - len(todo)} done, {len(todo)} to go\n")
for r in todo:
    print("=" * 80, f"\n[{r['query_id']} · {r['bucket']}] {r['question']}\n")
    print("REFERENCE:\n" + r["reference"] + "\n")
    print("ANSWER:\n" + r["answer"] + "\n")
    k = ""
    while k not in KEYS:
        k = input("label [c]orrect [p]artial [i]ncorrect [r]efused, q to quit: ").strip().lower()
        if k == "q":
            raise SystemExit
    r["human"] = KEYS[k]
    r["note"] = input("note (enter to skip): ").strip()
    P.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
print("all labelled")