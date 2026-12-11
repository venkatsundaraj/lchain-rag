import json, sys
from pathlib import Path
from collections import Counter
import re


ABSTAIN = re.compile(r"not (explicitly )?(provided|detailed|mentioned|specified|available|included|stated)"
                     r"|do(es)? not (contain|provide|mention|specify|include|detail|state)"
                     r"|\bmissing\b|no (specific )?(information|data)", re.I)

ans = {r["query_id"]: r for r in map(json.loads, Path(sys.argv[1]).read_text().splitlines())}
runs = [{r["query_id"]: r for r in map(json.loads, Path(p).read_text().splitlines())}
        for p in sys.argv[2:]]

# print(ans['1'])

assert len(runs) == 3 and all(set(r) == set(ans) for r in runs), "need 3 complete judge runs"

final, flips = {}, 0
for q in ans:
    votes = Counter(r[q]["judge_label"] for r in runs)
    label, n = votes.most_common(1)[0]
    label = label if n >= 2 else "partial"
    if label == "incorrect":
        contra = sum(bool(r[q].get("judge_contradiction")) for r in runs) >= 2
        zero = sorted(r[q].get("judge_present", 0) for r in runs)[1] == 0
        if not contra and zero and ABSTAIN.search(ans[q]["answer"]):
            label = "abstained"
    final[q] = label
    flips += len(votes) > 1

print(f"labels that changed across runs: {flips}/{len(ans)}")
print(f"no_verdict in any run: {sum(r[q] == 'no_verdict' for r in runs for q in ans)}\n")

L = ['correct', 'partial', 'incorrect', 'abstained', 'refused']
print(f"{'bucket':<8} {'n':>4} " + " ".join(f"{l:>9}" for l in L))

for i, b in enumerate(["chart", "table", "text", "other", "ALL"], 1):
    qs = [q for q in ans if b == "ALL" or ans[q]['bucket']==b] #['0', '2', '6', '12', '14', '16', '17', '20', '21', '23', '27', '29', '30',]
    if not qs: continue
    c = Counter(final[q] for q in qs) #[('partial':10), ('correct':2, ('incorrect':4)]
    print(f"{b:<8} {len(qs):>4} " + " ".join(f"{c[l] / len(qs):>9.1%}" for l in L))

print("\nfailures (incorrect or refused), by cause:")
fail = [q for q in ans if final[q] in ("incorrect", "refused", "abstained")] # total failure
miss = [q for q in fail if not ans[q]["gold_in_context"]] # retrieval failure
print(f"  retrieval miss (no gold page in top 5): {len(miss)}")
print(f"  reading miss (gold page present):       {len(fail) - len(miss)}")
Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + "_final.json").write_text(json.dumps(final))



# python -m app.vidore.score vidore_gen/b1_answers_gpt-4o-mini.jsonl vidore_gen/b1_answers_gpt-4o-mini__judge_claude-sonnet-5-5_r1.jsonl vidore_gen/b1_answers_gpt-4o-mini__judge_claude-sonnet-5-5_r2.jsonl vidore_gen/b1_answers_gpt-4o-mini__judge_claude-sonnet-5-5_r3.jsonl
# python -m app.vidore.score vidore_gen/b1b_answers_gpt-4o-mini.jsonl vidore_gen/b1b_answers_gpt-4o-mini__judge_claude-sonnet-5-5_r1.jsonl vidore_gen/b1b_answers_gpt-4o-mini__judge_claude-sonnet-5-5_r2.jsonl vidore_gen/b1b_answers_gpt-4o-mini__judge_claude-sonnet-5-5_r3.jsonl