import json
from collections import Counter
from pathlib import Path

G = Path("vidore_gen")
pick = json.loads((G / "b2diag_qids.json").read_text())
before = json.loads((G / "b1b_answers_gpt-4o-mini_final.json").read_text())
after = json.loads((G / "b2diag_answers_gpt-4o-mini_final.json").read_text())

good = {"correct", "partial"}
for kind in ["none_in_text", "some_in_text"]:
    qs = [q for q, k in pick.items() if k == kind]
    fixed = [q for q in qs if after[q] in good]
    print(f"{kind}: {len(fixed)}/{len(qs)} now correct or partial | after: {dict(Counter(after[q] for q in qs))}")
new_false = [q for q in pick if after[q] == "incorrect" and before[q] != "incorrect"]
print("NEW false statements (were not incorrect before):", new_false)