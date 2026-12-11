from pathlib import Path
import json
from app.config import settings
import anthropic
from collections import Counter
import sys

JUDGE_MODEL = "claude-sonnet-5-5"
GEN = Path('vidore_gen')
ANSWERS, TAG = Path(sys.argv[1]), sys.argv[2]  
# facts generated from the reference answer
FACTS = json.loads((GEN / "facts_gpt-4o_v2.json").read_text())
# facts graded against generated answer
ROWS = [json.loads(l) for l in ANSWERS.read_text().splitlines() if l.strip()]

OUT = GEN / f"{ANSWERS.stem}__judge_{JUDGE_MODEL}_{TAG}.jsonl"


TOOL = {"name": "grade", "description": "Record the grade.", "input_schema": {
    "type": "object", "required": ["facts", "contradiction", "contradiction_quote"],
    "properties": {
        "facts": {"type": "array", "items": {"type": "object", "required": ["n", "present", "quote"],
                  "properties": {"n": {"type": "integer"}, "present": {"type": "boolean"},
                                 "quote": {"type": "string"}}}},
        "contradiction": {"type": "boolean"},
        "contradiction_quote": {"type": "string"}}}}

PROMPT = """Grade an answer against a numbered list of reference facts.
For each fact: present = the answer states it (same meaning, any wording). Quote the answer's phrase, or "" if absent.
A fact that is a list is present only if every item in it is named.
contradiction = true only if the answer states something a fact makes false, including naming an item outside a closed list.
Extra information that does not conflict is not a contradiction. Quote the conflicting phrase, or "".
Use only the facts and the answer, no outside knowledge.

Question: {q}

Facts:
{facts}

Answer:
{a}"""

def derive(present, n, contra):
    if contra or present == 0: return "incorrect"
    return "correct" if present == n else "partial"


assert not OUT.exists(), "thexxxxxx"

client, out = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY), []

for r in ROWS:
    q = r["query_id"]
    if r["answer"].strip().startswith("NOT IN CONTEXT"):
        out.append({"query_id": q, "judge_label": "refused"}); continue
    facts = FACTS[q]
    
    content = PROMPT.format(q=r["question"], a=r["answer"],
                           facts="\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))) \
              + f"\n\nThere are exactly {len(facts)} facts. Grade each one, n = 1 to {len(facts)}." \
              + "\nRecord your grade by calling the grade tool. Do not answer in text."
    g, why = None, ""
    for attempt in range(3):
        msg = client.messages.create(model=JUDGE_MODEL, max_tokens=1024, tools=[TOOL],
                                     tool_choice={"type": "auto"},
                                     messages=[{"role": "user", "content": content}])
        uses = [b for b in msg.content if b.type == "tool_use"]
        if not uses:
            why = "no_verdict"; continue
        if len(uses[0].input["facts"]) != len(facts):
            why = f"bad_shape ({len(uses[0].input['facts'])} graded, {len(facts)} expected)"; continue
        g = uses[0].input; break
    if g is None:
        out.append({"query_id": q, "judge_label": why.split()[0], "why": why,
                    "stop_reason": msg.stop_reason})
        print(f"  !! {q}: {why} after 3 tries"); continue
    present = sum(f["present"] for f in g["facts"])
    out.append({"query_id": q, "judge_present": present, "judge_contradiction": g["contradiction"],
                "judge_label": derive(present, len(facts), g["contradiction"]),
                "raw": g, "stop_reason": msg.stop_reason, "attempts": attempt + 1})

OUT.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out))
print("wrote", OUT, len(out), "rows")
print("failed:", Counter(o["judge_label"] for o in out if o["judge_label"] in ("no_verdict", "bad_shape")))


    