from app.vidore.loader import Catalog
from app.vidore.retriever import load_eval_queries
from openai import OpenAI
from app.config import settings
import json, random
from pathlib import Path

GEN = Path("vidore_gen")
MODEL = "gpt-4o"
OUT = GEN / f"facts_{MODEL}_v2.json"          # v1 stays as the record

RULES = """Turn a reference answer into a list of key facts used to grade other answers.
1. Use only the reference answer. Never take items from the question, never add knowledge.
2. Every number, percentage and named item in the reference that answers the question must appear in a fact. Do not drop any.
3. Leave out context the question does not ask about (data sources, survey methods, side remarks).
4. Each fact is a complete statement with a subject and a claim ("Older workers participate less in training"), never a topic fragment ("Relation to COVID-19").
5. One claim per fact. Split "X and Y" into two facts.
6. Lists: if the question asks for a list of names, the whole list is ONE fact, "list: a, b, c". If the list items carry their own numbers, write one fact per item.
7. A yes/no question gets ONE fact: the verdict and what it applies to ("Yes: EU movers outperform nationals in digital skills in Malta, Finland, Czechia, Ireland and the Netherlands").
8. Keep numbers, directions of change ("fell from 14% to 11%"), units and names exactly as in the reference.
9. At most 8 facts. Short statements."""

import re
NUM = re.compile(r"\d+(?:[.,]\d+)?")

SCHEMA = {"name": "facts", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["facts"],
    "properties": {"facts": {"type": "array", "items": {"type": "string"}}}}}

def draft(client, question, reference):
    r = client.chat.completions.create(
        model=MODEL, temperature=0,
        response_format={"type": "json_schema", "json_schema": SCHEMA},
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": f"Question: {question}\n\nReference answer: {reference}"}])
    return json.loads(r.choices[0].message.content)["facts"]


def validate(cat):
    """Numbers in the reference that no fact mentions. Each one is a likely dropped fact."""
    auto = json.loads(OUT.read_text())
    flagged = 0
    for q, facts in auto.items():
        if q.startswith("_"): continue
        ref_nums = set(NUM.findall(cat.queries[q]["answer"]))
        joined = " ".join(facts)
        missing = sorted(n for n in ref_nums if n not in joined)
        if missing:
            flagged += 1
            print(f"[{q}] missing {missing}\n   REF: {cat.queries[q]['answer'][:200]}")
    print(f"\n{flagged} of {len(auto) - 2} queries have reference numbers not in any fact")

def run(cat):
    assert not OUT.exists(), "facts are frozen"
    qids, _ = load_eval_queries(cat)
    client, out = OpenAI(api_key=settings.OPENAI_API_KEY), {"_model": MODEL, "_rules": RULES}
    for i, q in enumerate(qids, 1):
        ref = cat.queries[q].get("answer")
        assert ref, (q, "no reference answer")
        out[q] = draft(client, cat.queries[q]["query"], ref)
        assert out[q], (q, "no facts drafted")
        if i % 50 == 0: print(f"  {i}/{len(qids)}")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("wrote", OUT, len(qids), "queries")

def compare(cat):
    """Side by side with the 25 reviewed lists."""
    auto = json.loads(OUT.read_text())
    reviewed = json.loads((GEN / "b0_facts.json").read_text())
    for q, mine in reviewed.items():
        if q.startswith("_"): continue
        print("=" * 72, f"\n[{q}] reviewed {len(mine)} | auto {len(auto[q])}")
        print("  reviewed:"); [print("   -", f) for f in mine]
        print("  auto:");     [print("   -", f) for f in auto[q]]


def check(cat):
    auto = json.loads(OUT.read_text())
    reviewed = set(json.loads((GEN/"b0_facts.json").read_text()))
    pool = sorted(q for q in auto if not q.startswith('_') and q not in reviewed)

    for q in random.Random(7).sample(pool, 20):
        print("=" * 72, f"\n[{q}] {cat.queries[q]['query']}\nREF: {cat.queries[q]['answer']}")
        for f in auto[q]: print("   -", f)



if __name__ =="__main__":
    import sys
    cat = Catalog.load()
    {"run":run, "compare":compare, "check":check, "validate": validate}[sys.argv[1]](cat)




# python -m app.vidore.facts run (writes _v2; v1 is kept).
# python -m app.vidore.facts validate. Some flags will be legitimate, such as a year that is only context. Go through each flag: either the fact was dropped, or the number is context. If more than 10 are real drops, paste them and we tighten the prompt again.
# python -m app.vidore.facts compare and check. check uses the same seed, so you see the same 20 queries as before, which makes it a direct before/after comparison. Look specifically at 1820, 74, 124, 6, 14, 71 and 265.