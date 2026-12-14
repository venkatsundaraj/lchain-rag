import json, re
from collections import Counter
from pathlib import Path
from app.vidore.loader import Catalog
from app.vidore.gen import page_text

G = Path("vidore_gen")
ans = {r["query_id"]: r for r in map(json.loads, (G / "b1b_answers_gpt-4o-mini.jsonl").read_text().splitlines()) if r}
final = json.loads((G / "b1b_answers_gpt-4o-mini_final.json").read_text())
facts = json.loads((G / "facts_gpt-4o_v2.json").read_text())
text = page_text(Catalog.load())
NUM, YEAR = re.compile(r"\d+(?:[.,]\d+)?"), re.compile(r"^(19|20)\d\d$")

def where(q):
    nums = {n for f in facts[q] for n in NUM.findall(f) if not YEAR.match(n)}
    if not nums: return "no_numbers"
    page = " ".join(text.get(c, "") for c in ans[q]["gold_in_context"])
    found = sum(n in page for n in nums)
    return "all_in_text" if found == len(nums) else "none_in_text" if found == 0 else "some_in_text"

pick = {q: where(q) for q in ans
        if final[q] in ("incorrect", "abstained", "refused") and ans[q]["gold_in_context"]
        and where(q) in ("some_in_text", "none_in_text")}
(G / "b2diag_qids.json").write_text(json.dumps(pick, indent=1))
print(len(pick), Counter(pick.values()))