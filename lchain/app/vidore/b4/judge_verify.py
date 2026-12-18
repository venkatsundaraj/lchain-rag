"""B4 runs 3 and 4: judge each hand claim against evidence, 3 runs each; then score.

usage (pass cat as gen.py builds it):
  from app.vidore.b4.verify_judge import run, score
  run(cat, "r1", mode="oracle")      # run 3: evidence = your gold page
  run(cat, "r1", mode="retrieved")   # run 4: evidence = top-K_JUDGE BM25 windows from the answer's 5 pages
  (first call of each run on an empty file stops after PILOT claims; call again to finish; then r2, r3)
  score(mode="oracle") / score(mode="retrieved")     # no API calls

Oracle scope: supported + contradicted claims with a text quote (139).
Retrieved scope: every labelled claim, also no_evidence and image_only ones, because without a person picking the
page these are the cases that can slip through: an unsupported claim judged supported is a miss too.
Retrieval is rerun here with evidence.py's code (deterministic) and checked against run 2's saved top passages.

Rules come from Project 2's entailment judge, adapted to report pages. Judge = Claude; answers = gpt-4o-mini.
Write the prediction before r1 of each mode.
"""
import hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from app.vidore.loader import Catalog
import anthropic
from app.config import settings

GEN = Path("vidore_gen")
FROZEN = [GEN / "b4_claims_human_v2.json", GEN / "b4_claims_human_more.json", GEN / "b4_claims_synthetic.json"]
SHA, EXCL = GEN / "b4_claims_FROZEN.sha256", GEN / "b4_claims_exclusions.json"
RUN2 = GEN / "b4_evidence_bm25_p3s2_k5_s2.json"
MODEL = "claude-sonnet-5-5"            # the one place to swap the model
PROMPT_VERSION = "v1"
MAX_CHARS = 6000                       # oracle: gold page cut like generation
K_JUDGE = 3                            # retrieved: top 3 passages, each widened to its neighbours (quote@3 = 91%)
PILOT, MAX_TRIES = 10, 3
PRICE_IN, PRICE_OUT = None, None       # USD per million tokens, from Anthropic's pricing page
LABELS = ("supported", "contradicted", "no_evidence")

TOOL = {
    "name": "record_verdict",
    "description": "Record the verdict for one claim against the evidence.",
    "input_schema": {"type": "object", "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "quote": {"type": "string", "description": "The deciding words copied exactly from the evidence; '' for no_evidence."},
        "reason": {"type": "string", "description": "One sentence."}},
        "required": ["label", "quote", "reason"]},
}

SYSTEM = """You are a strict fact-checker. You receive one CLAIM and EVIDENCE: text from pages of EU labour-market \
or social-policy reports. Decide whether the evidence supports the claim, contradicts it, or does not settle it.

Rules:
1. JUDGE ONLY FROM THE EVIDENCE. Your own knowledge is irrelevant. A claim you believe is true is still no_evidence \
if the evidence does not state or entail it.
2. supported: the evidence states the claim or entails it without a leap. Paraphrase is fine; an extra inference is not.
3. contradicted: the evidence asserts something INCOMPATIBLE with the claim: a different value for the same \
quantity, the opposite direction, a different country, year, group or unit. Absence of a fact is never a contradiction.
4. no_evidence: the evidence is on the topic but does not decide this specific claim, or is about something else. \
Choose it whenever you would have to guess.
5. NUMBERS: the same quantity with a different number is contradicted. Check that the number belongs to the same \
country, year, group and measure before calling it a contradiction. A rounded value marked "about"/"approximately" \
that matches after rounding is supported.
6. SCOPE: years, countries, age ranges, "in the EU", "percentage points" vs "%" are part of the claim.
7. COMPOUND CLAIMS: if any part is contradicted, the claim is contradicted. Otherwise, if any part is not settled by \
the evidence, the claim is no_evidence. Supported only when every part is supported.
8. Copy the deciding words exactly from the evidence into quote. Tables and figure labels in the text count as evidence.

Call record_verdict exactly once."""


def norm(t): return re.sub(r"\s*-\s*", "-", re.sub(r"\s+", " ", t)).strip().lower()   # pdf line-break hyphens
def sentences(t): return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.strip()) > 20]


def check_frozen():
    if not SHA.exists(): print("warning: no checksum file"); return
    for line in SHA.read_text().splitlines():
        digest, name = line.split()
        p = GEN / name
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            sys.exit(f"STOP: {name} changed since it was frozen")


def kind_of(c):
    k = "synthetic" if c.get("synthetic") else {"supported": "supported", "contradicted": "natural_contra",
                                                "no_evidence": "no_evidence"}[c["label"]]
    return ("img_" + k) if c.get("evidence_in") == "image_only" else k


def load_claims(mode):
    excl = json.loads(EXCL.read_text()) if EXCL.exists() else {}
    out = []
    for p in FROZEN:
        for c in json.loads(p.read_text()):
            if c["claim_id"] in excl or c["label"] not in LABELS or not c.get("claim"): continue
            text_ev = c.get("evidence_in") == "text" and c.get("page") and c.get("quote")
            if mode == "oracle" and (c["label"] == "no_evidence" or not text_ev): continue
            out.append({**c, "kind": kind_of(c)})
    return out


def retrieved_evidence(text, claims):
    """Top-K_JUDGE BM25 passages per claim, each widened to its neighbours; overlapping spans on a page merged."""
    from app.vidore.b4 import evidence as ev
    tmp = [{**c, "page": c.get("page") or c["pages"][0], "quote": c.get("quote") or ""} for c in claims]
    rows, _ = ev.run(text, tmp)
    saved = {r["claim_id"]: r for r in json.loads(RUN2.read_text())["rows"]} if RUN2.exists() else {}
    mism = sum(1 for r in rows if r["claim_id"] in saved and
               [(t["page"], t["text"]) for t in r["top"]] != [(t["page"], t["text"]) for t in saved[r["claim_id"]]["top"]])
    print(f"retrieval check vs run 2 file: {mism} claims differ (expect 0)")
    out = {}
    for r in rows:
        spans = {}
        for t in r["top"][:K_JUDGE]:                 # passage i covers sentences [2i, 2i+3); window = i-1 .. i+1
            i = t["passage_idx"]
            spans.setdefault(t["page"], set()).update(range(max(ev.STRIDE * (i - 1), 0), ev.STRIDE * (i + 1) + ev.PASS_SENTS))
        parts = []
        for p, idx in spans.items():
            sents = sentences(text.get(p, ""))
            idx = sorted(j for j in idx if j < len(sents))
            run_ = []
            for j in idx + [None]:
                if run_ and (j is None or j != run_[-1] + 1):
                    parts.append((p, " ".join(sents[k] for k in run_))); run_ = []
                if j is not None: run_.append(j)
            if not sents and text.get(p): parts.append((p, text[p][:600]))
        out[r["claim_id"]] = ("\n\n".join(f"[{n}] page {p}:\n{t}" for n, (p, t) in enumerate(parts, 1))
                              or "(no passages retrieved)", [p for p, _ in parts])
    return out


def out_path(mode, tag): return GEN / f"b4_verify_{mode}_{MODEL}_{PROMPT_VERSION}_{tag}.jsonl"


def judge(client, claim, evidence):
    msgs = [{"role": "user", "content": f"CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence}"}]
    tin = tout = 0
    for attempt in range(1, MAX_TRIES + 1):
        r = client.messages.create(model=MODEL, max_tokens=1024, system=SYSTEM, tools=[TOOL],
                                   tool_choice={"type": "auto"}, messages=msgs)
        tin, tout = tin + r.usage.input_tokens, tout + r.usage.output_tokens
        use = [b for b in r.content if b.type == "tool_use" and b.name == "record_verdict"]
        if use and use[0].input.get("label") in LABELS:
            return use[0].input, tin, tout, attempt
    return None, tin, tout, MAX_TRIES


def run(cat, tag, mode="oracle"):
    assert mode in ("oracle", "retrieved")
    from app.vidore.gen import page_text
    check_frozen()
    text = page_text(cat)
    claims = load_claims(mode)
    out = out_path(mode, tag)
    done = {json.loads(l)["claim_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [c for c in claims if c["claim_id"] not in done]
    pilot = not done
    if pilot: todo = todo[:PILOT]
    print(f"{mode} {tag}: {len(done)} done, {len(todo)} this call, {len(claims)} in scope -> {out.name}")
    # index built from EVERY claim in scope (not just this call's), so word weights and rankings are the same
    # on every resumed call and match run 2
    evid = retrieved_evidence(text, claims) if mode == "retrieved" and todo else {}
    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    tin_all = tout_all = 0
    with out.open("a") as f:
        for i, c in enumerate(todo, 1):
            if mode == "oracle": ev_text, ev_pages = text.get(c["page"], "")[:MAX_CHARS], [c["page"]]
            else: ev_text, ev_pages = evid[c["claim_id"]]
            v, tin, tout, attempts = judge(client, c["claim"], ev_text)
            tin_all, tout_all = tin_all + tin, tout_all + tout
            row = {"claim_id": c["claim_id"], "kind": c["kind"], "gold": c["label"], "bucket": c["bucket"],
                   "gold_page": c.get("page"), "evidence_pages": ev_pages,
                   "gold_page_in_evidence": c.get("page") in ev_pages if c.get("page") else None,
                   "judge": v["label"] if v else "no_verdict", "quote": v.get("quote", "") if v else "",
                   "quote_ok": bool(v and v.get("quote") and norm(v["quote"]) in norm(ev_text)),
                   "reason": v.get("reason", "") if v else "", "attempts": attempts,
                   "input_tokens": tin, "output_tokens": tout,
                   "config": {"model": MODEL, "prompt": PROMPT_VERSION, "mode": mode,
                              "max_chars": MAX_CHARS, "k_judge": K_JUDGE}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            print(f"  {i}/{len(todo)} {c['claim_id']:12} [{c['kind']}] gold {c['label']:12} judge {row['judge']}")
    n = max(len(todo), 1)
    print(f"\ntokens this call: {tin_all} in / {tout_all} out; per claim {tin_all // n} / {tout_all // n}")
    left = len(claims) - len(done) - len(todo)
    if PRICE_IN and PRICE_OUT:
        per = (tin_all * PRICE_IN + tout_all * PRICE_OUT) / 1e6 / n
        print(f"cost per claim ${per:.4f}; remaining {left} ~ ${per * left:.2f}; all 3 runs ~ ${per * len(claims) * 3:.2f}")
    if pilot and left: print("PILOT done. Read the rows, then call run() again.")


def score(mode="oracle", tags=("r1", "r2", "r3")):
    runs = {}
    for t in tags:
        p = out_path(mode, t)
        if p.exists(): runs[t] = {r["claim_id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}
    assert runs, "no run files"
    ids = set.intersection(*(set(r) for r in runs.values()))
    print(f"{mode}: runs {list(runs)}; claims in all runs: {len(ids)}")
    final, flips = {}, []
    for cid in ids:
        votes = Counter(runs[t][cid]["judge"] for t in runs)
        top, n = votes.most_common(1)[0]
        final[cid] = top if n * 2 > len(runs) else "no_evidence"      # no majority -> no_evidence (safe side)
        if len(votes) > 1: flips.append((cid, dict(votes)))
    first = next(iter(runs.values()))
    mat = defaultdict(Counter)
    for cid in ids: mat[first[cid]["kind"]][final[cid]] += 1
    cols = list(LABELS) + ["no_verdict"]
    kinds = ["supported", "natural_contra", "synthetic", "no_evidence",
             "img_supported", "img_natural_contra", "img_synthetic"]
    print(f"\n{'gold kind':20}" + "".join(f"{c:>14}" for c in cols) + f"{'n':>6}")
    for k in kinds:
        n = sum(mat[k].values())
        if n: print(f"{k:20}" + "".join(f"{mat[k][c]:>14}" for c in cols) + f"{n:>6}")
    tot = lambda k: sum(mat[k].values())
    print(f"\nfalse-supported   synthetic {mat['synthetic']['supported']}/{tot('synthetic')}   "
          f"natural {mat['natural_contra']['supported']}/{tot('natural_contra')}"
          + (f"   image-only natural {mat['img_natural_contra']['supported']}/{tot('img_natural_contra')}"
             if tot('img_natural_contra') else "") + "   <- target 0")
    if tot("no_evidence"):
        print(f"unsupported passed  no_evidence judged supported {mat['no_evidence']['supported']}/{tot('no_evidence')}"
              "   <- target 0")
    print(f"supported recall  {mat['supported']['supported']}/{tot('supported')} "
          f"({mat['supported']['supported'] / max(tot('supported'), 1):.0%})")
    print(f"contradiction caught  synthetic {mat['synthetic']['contradicted']}/{tot('synthetic')}   "
          f"natural {mat['natural_contra']['contradicted']}/{tot('natural_contra')}")
    if mode == "retrieved":
        gp = [first[c]["gold_page_in_evidence"] for c in ids if first[c]["gold_page_in_evidence"] is not None]
        print(f"gold page among evidence pages: {sum(gp)}/{len(gp)}")
    bad_q = sum(1 for t in runs for cid in ids if runs[t][cid]["judge"] in ("supported", "contradicted")
                and not runs[t][cid]["quote_ok"])
    print(f"verdict quotes not found in evidence: {bad_q}; flips across runs: {len(flips)}")
    print("\nDISAGREEMENTS (gold vs majority):")
    for cid in sorted(ids):
        r = first[cid]
        if final[cid] != r["gold"]:
            print(f"  {cid:12} [{r['kind']}] gold {r['gold']:12} judge {final[cid]:12} | {r['reason'][:150]}")
    out = GEN / f"b4_verify_{mode}_{MODEL}_{PROMPT_VERSION}_final.json"
    out.write_text(json.dumps({"final": final, "flips": flips, "matrix": {k: dict(v) for k, v in mat.items()}}, indent=1))
    print("\nsaved:", out)

if __name__ == "__main__":
    cat = Catalog.load()
    # run(cat, "r1")   # pilot: 10 claims, read them, then run(cat, "r1") again
    # run(cat, "r2"); 
    # run(cat, "r3")
    # score()

    run(cat, "r1", mode="retrieved")   # pilot 10, then call again
    run(cat, "r2", mode="retrieved"); 
    run(cat, "r3", mode="retrieved")
    score(mode="retrieved")

    # run(cat, "r1", mode="retrieved")