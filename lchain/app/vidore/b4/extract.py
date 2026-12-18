"""B4 run 1a: extract atomic claims from B1b answers with Claude Haiku.

usage:
  python -m app.vidore.b4.extract labelled    # only the answers in the frozen claims set (~55)
  python -m app.vidore.b4.extract all         # all 318 B1b answers (run 5, later)

Resumable: one row per answer, appended and flushed as it arrives.
First call on an empty output stops after PILOT answers and prints real token use; run it again to continue.
Rules carried over from Project 2's extractor (app/verify/claims.py), plus three for ViDoRe: numbers verbatim,
"the pages do not say" statements marked not verifiable, cited page ids kept.
"""
import json, sys
from pathlib import Path

import anthropic
from app.config import settings

GEN = Path("vidore_gen")
ANSWERS = GEN / "b1b_answers_gpt-4o-mini.jsonl"
FROZEN = [GEN / "b4_claims_human_v2.json", GEN / "b4_claims_human_more.json"]
MODEL = "claude-haiku-5-5"          # the one place to swap the model
PROMPT_VERSION = "x1"               # bump when SYSTEM changes; it is part of the output file name
PILOT = 10
MAX_TRIES = 3
PRICE_IN, PRICE_OUT = None, None    # USD per million tokens; fill from Anthropic's pricing page to print cost

TOOL = {
    "name": "record_claims",
    "description": "Record every claim extracted from the answer.",
    "input_schema": {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "One atomic, self-contained factual claim."},
                "verifiable": {"type": "boolean", "description": "False for statements about what the pages "
                               "contain or lack, hedges, refusals and opinions."},
                "cited_pages": {"type": "array", "items": {"type": "string"},
                                "description": "Page ids cited for this claim, digits only, e.g. ['445']."}},
            "required": ["text", "verifiable", "cited_pages"]}}},
        "required": ["claims"]},
}

SYSTEM = """You decompose an answer into atomic factual claims for verification against source pages.

Rules:
1. ATOMIC: one verifiable fact per claim. Split compound sentences and lists into one claim per item.
2. SELF-CONTAINED: resolve pronouns and implicit references using the question, so a reader who has not seen the \
question or the answer understands the claim ("this group" -> "underemployed people in the EU").
3. PRESERVE SCOPE: keep years, countries, regions, age ranges, units and qualifiers ("in 2023", "in the EU", \
"aged 30-54", "percentage points"). Dropping them changes the claim's truth.
4. NUMBERS VERBATIM: copy every number exactly as the answer wrote it. Never compute, round, convert or correct.
5. FAITHFUL: restate what the answer ASSERTS, even if you believe it is wrong. You are restating, not correcting.
6. NOT VERIFIABLE: statements about what the pages, documents or provided information contain or lack \
("the pages do not provide X", "missing information: X", "it is unclear whether"), verdicts on the question \
("the statement in the question is incorrect"), hedges and refusals. Keep them, with verifiable=false.
7. CITATIONS: remove markers like [p445] from the text; put the cited page ids in cited_pages ([] if none).
8. COMPLETE: every factual assertion in the answer must appear in some claim.

Call record_claims exactly once."""


def extract(client, question, answer):
    msgs = [{"role": "user", "content": f"Question:\n{question}\n\nAnswer to decompose:\n{answer}"}]
    tin = tout = 0
    r = None
    for attempt in range(1, MAX_TRIES + 1):
        r = client.messages.create(model=MODEL, max_tokens=4096, system=SYSTEM, tools=[TOOL],
                                   tool_choice={"type": "auto"}, messages=msgs)
        tin, tout = tin + r.usage.input_tokens, tout + r.usage.output_tokens
        use = [b for b in r.content if b.type == "tool_use" and b.name == "record_claims"]
        if use and isinstance(use[0].input.get("claims"), list):
            return use[0].input["claims"], tin, tout, attempt, r.stop_reason
    return None, tin, tout, MAX_TRIES, r.stop_reason


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    assert mode in ("labelled", "all"), __doc__
    rows = [json.loads(l) for l in ANSWERS.read_text().splitlines() if l.strip()]
    if mode == "labelled":
        want = {str(c["query_id"]) for p in FROZEN for c in json.loads(p.read_text())}
        rows = [r for r in rows if str(r["query_id"]) in want]
        assert rows, "no answers matched the frozen claims files"

    out = GEN / f"b4_extract_{mode}_{MODEL}_{PROMPT_VERSION}.jsonl"
    seed = GEN / f"b4_extract_labelled_{MODEL}_{PROMPT_VERSION}.jsonl"
    if mode == "all" and not out.exists() and seed.exists():     # reuse the answers already extracted in run 1
        out.write_text(seed.read_text())
        print(f"seeded {out.name} with {len(seed.read_text().splitlines())} answers from run 1")
    done = {str(json.loads(l)["query_id"]) for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [r for r in rows if str(r["query_id"]) not in done]
    pilot = not done
    if pilot: todo = todo[:PILOT]
    print(f"{len(done)} done, {len(todo)} this call, {len(rows)} in scope ->", out)

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    tin_all = tout_all = 0
    with out.open("a") as f:
        for i, r in enumerate(todo, 1):
            claims, tin, tout, attempts, stop = extract(client, r["question"], r["answer"])
            tin_all, tout_all = tin_all + tin, tout_all + tout
            f.write(json.dumps({"query_id": str(r["query_id"]), "bucket": r["bucket"], "pages": r["pages"],
                                "claims": claims, "failed": claims is None, "attempts": attempts,
                                "stop_reason": stop, "input_tokens": tin, "output_tokens": tout,
                                "config": {"model": MODEL, "prompt": PROMPT_VERSION}},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {i}/{len(todo)} q{r['query_id']}: "
                  + ("FAILED" if claims is None else f"{len(claims)} claims") + f" ({attempts} tries)")

    n = max(len(todo), 1)
    print(f"\ntokens this call: {tin_all} in / {tout_all} out; per answer {tin_all // n} in / {tout_all // n} out")
    left = len(rows) - len(done) - len(todo)
    if PRICE_IN and PRICE_OUT:
        per = (tin_all * PRICE_IN + tout_all * PRICE_OUT) / 1e6 / n
        print(f"cost per answer ${per:.4f}; this call ${per * n:.3f}; remaining {left} answers ~ ${per * left:.2f}")
    if pilot and left:
        print(f"PILOT done. Read 3 rows of {out.name}, then run again to do the remaining {left}.")


if __name__ == "__main__":
    main()