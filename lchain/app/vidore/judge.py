from pathlib import Path
import json
from app.config import settings
import anthropic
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
    
    msg = client.messages.create(
        model=JUDGE_MODEL, max_tokens=1024,
        tools=[TOOL], tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": PROMPT.format(
            q=r["question"], a=r["answer"],
            facts="\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1)))
            + "\n\nRecord your grade by calling the grade tool. Do not answer in text."}])

    uses = [b for b in msg.content if b.type == "tool_use"]
    if not uses:
        text = " ".join(b.text for b in msg.content if b.type == "text")
        out.append({"query_id": q, "judge_label": "no_verdict", "text": text,
                    "stop_reason": msg.stop_reason})
        print(f"  !! {q}: no tool call ({msg.stop_reason})")
        continue
    g = uses[0].input
    assert len(facts) == len(g['facts']), (q, "this has been graded for something different")
    present = sum(i['present'] for i in g['facts'])
    out.append({"query_id":q, "judge_present": present, "judge_contradiction": g["contradiction"],
                "judge_label": derive(present, len(facts), g["contradiction"]),
                "raw": g, "stop_reason": msg.stop_reason})

OUT.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out))
print("wrote", OUT, len(out), "rows")
print("no_verdict:", sum(o["judge_label"] == "no_verdict" for o in out), "of", len(out))


    