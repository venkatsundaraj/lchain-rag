import json
from collections import Counter
from pathlib import Path
from app.vidore.loader import Catalog
from app.vidore.gen import page_text, MAX_CHARS
import re

GEN = Path("vidore_gen")
ans = {r["query_id"]: r for r in map(json.loads, (GEN / "b1b_answers_gpt-4o-mini.jsonl").read_text().splitlines())}
final = json.loads((GEN / "b1_final.json").read_text())
text = page_text(Catalog.load())

def cause(r):
    lens = [len(text.get(c, "")) for c in r["gold_in_context"]]
    if all(n < 300 for n in lens): return "sparse"        # gold page has almost no text: chart/image page
    if any(n > MAX_CHARS for n in lens): return "truncated" # gold page longer than what the prompt kept
    return "text_ok"                                      # full text was in the prompt; the model still failed

miss = [q for q in ans if final[q] in ("incorrect", "refused") and ans[q]["gold_in_context"]]
c = Counter((ans[q]["bucket"], final[q], cause(ans[q])) for q in miss)
print(f"reading misses: {len(miss)}\n")
print(f"{'bucket':<7} {'label':<10} {'sparse':>7} {'truncated':>10} {'text_ok':>8}")
for b in ["chart", "table", "text", "other"]:
    for l in ["refused", "incorrect"]:
        row = [c[(b, l, k)] for k in ("sparse", "truncated", "text_ok")]
        if sum(row): print(f"{b:<7} {l:<10} {row[0]:>7} {row[1]:>10} {row[2]:>8}")
print("\n5 text_ok refusals to read by hand:",
      [q for q in miss if final[q] == "refused" and cause(ans[q]) == "text_ok"][:5])


NUM = re.compile(r"\d+(?:[.,]\d+)?")
YEAR = re.compile(r"^(19|20)\d\d$")
facts = json.loads((GEN / "facts_gpt-4o_v2.json").read_text())

def where(q):
    nums = {n for f in facts[q] for n in NUM.findall(f) if not YEAR.match(n)}
    if not nums: return "no_numbers"
    page = " ".join(text.get(c, "") for c in ans[q]["gold_in_context"])
    found = sum(n in page for n in nums)
    return "all_in_text" if found == len(nums) else "none_in_text" if found == 0 else "some_in_text"

K = ["all_in_text", "some_in_text", "none_in_text", "no_numbers"]
w = Counter((ans[q]["bucket"], final[q], where(q)) for q in miss)
print(f"\n{'bucket':<7} {'label':<10} " + " ".join(f"{k:>13}" for k in K))
for b in ["chart", "table", "text", "other"]:
    for l in ["refused", "incorrect"]:
        row = [w[(b, l, k)] for k in K]
        if sum(row): print(f"{b:<7} {l:<10} " + " ".join(f"{x:>13}" for x in row))
print("\nrefused although every number is in the text:",
      [q for q in miss if final[q] == "refused" and where(q) == "all_in_text"][:8])