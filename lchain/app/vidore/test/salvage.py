import json
from pathlib import Path
p = Path("vidore_gen/b2_answers_gpt-4o-mini.jsonl")
last = None
for line in p.read_text().splitlines():
    try: last = json.loads(line)
    except json.JSONDecodeError: pass          # a half-written final line
rows = last if isinstance(last, list) else []
p.rename(p.with_suffix(".broken.jsonl"))         # keep the original
p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print("rescued", len(rows), "answers")