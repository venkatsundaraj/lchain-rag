"""B4 run 5: end-to-end verification of all 318 B1b answers, then compare with the B1b grading.

Steps (same parts as runs 1-4, no hand labels anywhere):
  1. claims   : extract.py all  (Haiku; reuses run 1's 55 answers)            -> b4_extract_all_...jsonl
  2. evidence : BM25 top-3 windows from that answer's 5 pages (run 4's code)
  3. judge    : Sonnet, prompt v1, ONE run per claim (run 4: 4 flips in 171)
  4. flag     : answer flagged if any claim is contradicted ("strict");
                "loose" also flags answers with any no_evidence claim
  5. compare  : flags vs the B1b grading (correct / partial / false / abstained)

usage (pass cat as gen.py builds it):
  python -m app.vidore.b4.extract all          # first, until it reports nothing left
  from app.vidore.b4.e2e import run, score
  run(cat)        # first call: PILOT claims, prints tokens; call again to finish (resumable)
  score()         # no API calls

Write your prediction before run(): of the answers the B1b grading found FALSE (contradicted a reference fact),
what share will the verifier flag? And how many CORRECT answers will it flag (false alarms)?
Remember the claims-set finding: only 8 of 12 judge-flagged answers had a page-contradicted claim.
"""
import glob, json
from collections import Counter, defaultdict
from pathlib import Path
from app.vidore.loader import Catalog
import anthropic
from app.config import settings
from app.vidore.b4 import judge_verify as vj

GEN = Path("vidore_gen")
EXTRACT = GEN / "b4_extract_all_claude-haiku-5-5_x1.jsonl"
FINAL_B1B = GEN / "b1b_answers_gpt-4o-mini_final.json"
OUT = GEN / f"b4_e2e_{vj.MODEL}_{vj.PROMPT_VERSION}_k{vj.K_JUDGE}.jsonl"
PILOT = 20


def load_claims():
    rows = [json.loads(l) for l in EXTRACT.read_text().splitlines() if l.strip()]
    failed = [r["query_id"] for r in rows if r["failed"]]
    claims = [{"claim_id": f"{r['query_id']}_e{i}", "query_id": r["query_id"], "bucket": r["bucket"],
               "pages": r["pages"], "claim": c["text"], "label": "no_evidence"}       # label unused; ev.run needs it
              for r in rows if not r["failed"] for i, c in enumerate(r["claims"]) if c["verifiable"]]
    print(f"{len(rows)} answers extracted ({len(failed)} failed: {failed[:10]}); {len(claims)} verifiable claims")
    return claims, rows


def run(cat):
    from app.vidore.gen import page_text
    claims, _ = load_claims()
    done = {json.loads(l)["claim_id"] for l in OUT.read_text().splitlines() if l.strip()} if OUT.exists() else set()
    todo = [c for c in claims if c["claim_id"] not in done]
    pilot = not done
    if pilot: todo = todo[:PILOT]
    print(f"{len(done)} done, {len(todo)} this call -> {OUT.name}")
    if not todo: return
    text = page_text(cat)
    evid = vj.retrieved_evidence(text, [{**c, "kind": "e2e"} for c in claims])   # index over ALL claims: stable
    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    tin_all = tout_all = 0
    with OUT.open("a") as f:
        for i, c in enumerate(todo, 1):
            ev_text, ev_pages = evid[c["claim_id"]]
            v, tin, tout, attempts = vj.judge(client, c["claim"], ev_text)
            tin_all, tout_all = tin_all + tin, tout_all + tout
            row = {"claim_id": c["claim_id"], "query_id": c["query_id"], "bucket": c["bucket"], "claim": c["claim"],
                   "evidence_pages": ev_pages, "judge": v["label"] if v else "no_verdict",
                   "quote": v.get("quote", "") if v else "",
                   "quote_ok": bool(v and v.get("quote") and vj.norm(v["quote"]) in vj.norm(ev_text)),
                   "reason": v.get("reason", "") if v else "", "attempts": attempts,
                   "input_tokens": tin, "output_tokens": tout,
                   "config": {"model": vj.MODEL, "prompt": vj.PROMPT_VERSION, "k_judge": vj.K_JUDGE}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if i % 25 == 0 or pilot: print(f"  {i}/{len(todo)} {c['claim_id']:10} {row['judge']}")
    n = max(len(todo), 1)
    print(f"\ntokens this call: {tin_all} in / {tout_all} out; per claim {tin_all // n} / {tout_all // n}")
    left = len(claims) - len(done) - len(todo)
    if vj.PRICE_IN and vj.PRICE_OUT:
        per = (tin_all * vj.PRICE_IN + tout_all * vj.PRICE_OUT) / 1e6 / n
        print(f"cost per claim ${per:.4f}; remaining {left} claims ~ ${per * left:.2f}")
    if pilot and left: print(f"PILOT done ({left} claims left). Read the rows, then call run() again.")


def b1b_groups():
    """B1b grading per answer: correct / partial / false (judged contradiction) / abstained / other."""
    final = json.loads(FINAL_B1B.read_text())
    votes = Counter()
    for p in sorted(glob.glob(str(GEN / "b1b_answers_gpt-4o-mini__judge_*_r[123].jsonl"))):
        for r in map(json.loads, Path(p).read_text().splitlines()):
            if r.get("judge_contradiction"): votes[str(r["query_id"])] += 1
    g = {}
    for q, lab in final.items():
        if lab == "incorrect" and votes[q] >= 2: g[q] = "false"
        elif lab in ("correct", "partial", "abstained"): g[q] = lab
        else: g[q] = "other"                       # off-target incorrect, bad_shape
    return g


def score():
    claims, rows = load_claims()
    verd = {r["claim_id"]: r for r in map(json.loads, OUT.read_text().splitlines()) if r}
    per = defaultdict(Counter)
    for c in claims:
        if c["claim_id"] in verd: per[c["query_id"]][verd[c["claim_id"]]["judge"]] += 1
    missing = len(claims) - sum(sum(v.values()) for v in per.values())
    print(f"claims judged: {len(claims) - missing}/{len(claims)}"
          + (f"  ({missing} not judged yet: scores are partial)" if missing else ""))
    tot = Counter(v["judge"] for v in verd.values())
    print("claim verdicts:", dict(tot))

    groups = b1b_groups()
    table = defaultdict(Counter)
    for r in rows:
        q = str(r["query_id"]); g = groups.get(q, "other"); v = per.get(q, Counter())
        strict = v["contradicted"] > 0
        loose = strict or v["no_evidence"] > 0
        table[g]["n"] += 1; table[g]["strict"] += strict; table[g]["loose"] += loose
        table[g]["no_claims"] += sum(v.values()) == 0
        table[g]["claims"] += sum(v.values()); table[g]["contra_claims"] += v["contradicted"]
        table[g]["noev_claims"] += v["no_evidence"]
    print(f"\n{'B1b grading':12}{'answers':>9}{'flag strict':>13}{'flag loose':>12}{'claims':>8}"
          f"{'contra':>8}{'no_ev':>8}{'0 claims':>10}")
    for g in ("false", "correct", "partial", "abstained", "other"):
        t = table[g]
        if t["n"]:
            print(f"{g:12}{t['n']:>9}{t['strict']:>8} {t['strict'] / t['n']:>4.0%}{t['loose']:>7} {t['loose'] / t['n']:>4.0%}"
                  f"{t['claims']:>8}{t['contra_claims']:>8}{t['noev_claims']:>8}{t['no_claims']:>10}")
    f, c = table["false"], table["correct"]
    if f["n"] and c["n"]:
        print(f"\nfalse answers caught (strict): {f['strict']}/{f['n']}   false alarms on correct answers: "
              f"{c['strict']}/{c['n']}")
    out = GEN / f"b4_e2e_{vj.MODEL}_{vj.PROMPT_VERSION}_summary.json"
    out.write_text(json.dumps({"per_answer": {q: dict(v) for q, v in per.items()}, "groups": groups,
                               "table": {k: dict(v) for k, v in table.items()}}, indent=1))
    print("saved:", out)



if __name__ == "__main__":
    # cat = Catalog.load()
    # run(cat)      # pilot: 20 claims; check tokens and cost, then run(cat) again to finish
    # score()


    # import json
    # from collections import Counter
    # s = json.load(open("vidore_gen/b4_e2e_claude-sonnet-5-5_v1_summary.json"))
    # rows = {str(r["query_id"]): r for r in map(json.loads, open("vidore_gen/b1b_answers_gpt-4o-mini.jsonl"))}
    # c = Counter()
    # for q, g in s["groups"].items():
    #     if g != "false": continue
    #     v = s["per_answer"].get(q, {})
    #     caught = v.get("contradicted", 0) > 0
    #     gic = bool(rows[q]["gold_in_context"])          # list -> True if any gold page was in context
    #     c[(caught, gic, rows[q]["bucket"])] += 1
    #     if not caught: print(q, rows[q]["bucket"], "gold_in_context", rows[q]["gold_in_context"], v)
    # print()
    # for k, n in sorted(c.items(), key=str): print("caught=%s gold_in_ctx=%s %s" % k, n)

    # import json, glob
    # ids = {"73", "1810", "116", "155"}
    # j = [p for p in glob.glob("vidore_gen/b1b_answers_gpt-4o-mini__judge_*_r1.jsonl")][0]
    # for r in map(json.loads, open(j)):
    #     if str(r["query_id"]) in ids: print(r["query_id"], "B1B JUDGE:", str(r["raw"])[:600], "\n")
    # for r in map(json.loads, open("vidore_gen/b4_e2e_claude-sonnet-5-5_v1_k3.jsonl")):
    #     if r["query_id"] in ids: print(r["claim_id"], r["judge"], "|", r["claim"][:150])

    import json, glob
    for p in sorted(glob.glob("vidore_gen/b1b_answers_gpt-4o-mini__judge_*_r[123].jsonl")):
        for r in map(json.loads, open(p)):
            if str(r["query_id"]) in {"116", "1810"}: print(p[-8:], r["query_id"], r["raw"].get("contradiction"), "|", r["raw"].get("contradiction_quote"))