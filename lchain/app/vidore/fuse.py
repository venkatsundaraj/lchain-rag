import json, sys
from collections import defaultdict
from app.vidore.loader import Catalog, RUNS, score_run, save_run, print_report

def load(name):
    return {r["query_id"]: r["ranked"]
            for r in map(json.loads, (RUNS / f"{name}.jsonl").read_text().splitlines()) if r}

def rrf(lists, k=60):
    score = defaultdict(float)
    for ranked in lists:
        for i, cid in enumerate(ranked):
            score[cid] += 1 / (k + i + 1)
    return sorted(score, key=score.get, reverse=True)

if __name__ == "__main__":
    names = sys.argv[1:]
    assert len(names) >= 2, "give at least two run names"
    runs = [load(n) for n in names]
    qids = set(runs[0])
    assert all(set(r) == qids for r in runs), "runs cover different queries"

    rows = [{"query_id": q, "ranked": rrf([r[q] for r in runs])[:20]} for q in sorted(qids)]

    out = "rrf_" + "+".join(names)
    (RUNS / f"{out}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    cat = Catalog.load()
    res = score_run(rows, cat, config={"name": out, "retriever": "rrf", "sources": names, "k_rrf": 60})
    print_report(res); print("saved:", save_run(res, out))