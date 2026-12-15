import difflib, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
 
GEN = Path("vidore_gen")
FROZEN = [GEN / "b4_claims_human_v2.json", GEN / "b4_claims_human_more.json"]
SHA = GEN / "b4_claims_FROZEN.sha256"
MATCH, RECALL, BORDER = 0.60, 0.80, 0.40
STOP = set("a an the is are was were be been it its in on of to for with and or as that this by at from "
           "which their than more also has have had".split())


def check_frozen():
    if not SHA.exists(): print("warning: no checksum file, frozen files not verified"); return
    for line in SHA.read_text().splitlines():
        digest, name = line.split()
        p = GEN / name
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            sys.exit(f"STOP: {name} changed since it was frozen")
    print("frozen files verified")



def clean(t): return re.sub(r"\s*(\[p\d+\])+", "", t)
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", t.lower())).strip()
def toks(t): return {w for w in norm(t).split() if w not in STOP}
def sim(a, b): return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
def nums(t):
    t = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", t)                 # 859,000 / 859 000 -> 859000
    out = {n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", t)}
    return {n for n in out if not (n.isdigit() and len(n) == 4 and 1900 <= int(n) <= 2100)}   # years: context, not values



if __name__ == "__main__":
    check_frozen()
    ext_path = Path(sys.argv[1])
    ext = {r["query_id"]: r for r in map(json.loads, ext_path.read_text().splitlines()) if r}
    gold = [c for p in FROZEN for c in json.loads(p.read_text()) if c.get('claim') and c["label"] in ("supported", "contradicted", "no_evidence")]

    print(gold[:2])

    rows, res = [], defaultdict(Counter)
    meta = Counter()
    for r in ext.values():
        for c in r["claims"] or []: meta["verifiable" if c["verifiable"] else "not_verifiable"] += 1
    for g in gold:
        q, text = str(g["query_id"]), clean(g["claim"])
        r = ext.get(q)
        if r is None or r["failed"]:
            status, best, rec, nok = "not_extracted", ("", 0.0), 0.0, False
        else:
            cands = [c["text"] for c in r["claims"] if c["verifiable"]]
            best = max(((c, sim(text, c)) for c in cands), key=lambda x: x[1], default=("", 0.0))
            union = " ".join(cands)
            rec = len(toks(text) & toks(union)) / max(len(toks(text)), 1)
            nok = nums(text) <= nums(union)
            words = best[1] >= MATCH or rec >= RECALL
            status = ("covered" if nok else "altered") if words else ("borderline" if best[1] >= BORDER else "missed")
        for key in ("ALL", g["label"], g["bucket"]): res[key][status] += 1
        rows.append({"claim_id": g["claim_id"], "label": g["label"], "bucket": g["bucket"], "status": status,
                     "gold": text, "best_match": best[0], "sim": round(best[1], 3), "token_recall": round(rec, 3),
                     "missing_numbers": sorted(nums(text) - nums(" ".join(
                         c["text"] for c in (r["claims"] or []) if c["verifiable"]))) if r and not r["failed"] else []})
 
    cols = ["covered", "altered", "borderline", "missed", "not_extracted"]
    print(f"\n{len(gold)} hand claims, {len(ext)} answers extracted; extracted claims: {dict(meta)}\n")
    print(f"{'':14}" + "".join(f"{c:>14}" for c in cols) + f"{'coverage':>10}")
    for key in ["ALL", "supported", "contradicted", "no_evidence", "chart", "table", "text", "other"]:
        n = sum(res[key].values())
        if n: print(f"{key:14}" + "".join(f"{res[key][c]:>14}" for c in cols) + f"{res[key]['covered'] / n:>10.0%}")
 
    for st in ("altered", "borderline", "missed"):
        hits = [x for x in rows if x["status"] == st]
        if hits: print(f"\n{st.upper()} ({len(hits)}):")
        for x in hits:
            print(f"  {x['claim_id']} [{x['label']}] sim {x['sim']} recall {x['token_recall']} "
                  f"missing nums {x['missing_numbers']}\n    gold: {x['gold'][:160]}\n    best: {x['best_match'][:160]}")
 
    out = GEN / f"b4_coverage__{ext_path.stem}.json"
    out.write_text(json.dumps({"extraction": ext_path.name, "thresholds": [MATCH, RECALL, BORDER],
                               "summary": {k: dict(v) for k, v in res.items()}, "rows": rows},
                              indent=1, ensure_ascii=False))
    print("\nsaved:", out)



# python -m app.vidore.b4.coverage vidore_gen/b4_extract_labelled_claude-haiku-5-5_x1.jsonl



# def hello():
#     ext = sys.argv[1]
#     ext_val = {r["query_id"]:q for r in map(json.loads, Path(ext).read_text().splitlines())}
#     gold = {c for p in FROZEN for c in json.loads(p.read_text()) if c.get('claim') and c["label"] in ("supported", "contradicted", "no_evidence")}

#     for g in gold:
#         q, claim = g['query_id'], g["claim"]
#         e = ext_val.get(q)

#         cands = [c for c in e["claims"] if c["verifiable"]]

#         best = max(((c, sim(text, c)) for c in cands), key=lambda x: x[1], default=("", 0.0))
