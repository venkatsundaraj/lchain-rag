"""B4 step 1c: clean the hand labels (v1 -> v2) and check every evidence row.

usage:
  fix(): python -c "from app.vidore.b4.fix_claims import fix; fix()"
         reads b4_claims_human_v1.json, writes b4_claims_human_v2.json (v1 is never touched)
  check(cat): run like label_claims (pass cat as gen.py builds it); lists rows still to fix by hand
"""
import json, re
from pathlib import Path
from app.vidore.loader import Catalog

GEN = Path("vidore_gen")
V1, V2 = GEN / "b4_claims_human_v1.json", GEN / "b4_claims_human_v2.json"

# claims about what the pages lack describe the pages, not the world -> skip (rule agreed 2026-12-13)
META = re.compile(r"\b(missing|not (?:provided|specified|detailed|mentioned|included|given)|"
                  r"do(?:es)? not (?:provide|specify|include|contain|mention|detail)|"
                  r"provided (?:pages|documents)|source (?:pages|documents))\b", re.I)

def clean(t):
    t = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", t)            # arrow-key junk
    t = re.sub(r"\s*(\[p\d+\])+", "", t).strip()           # citations
    t = re.sub(r"^n (?=[A-Z])", "In ", t)                  # lost first letter
    return t

def fix():
    rows = json.loads(V1.read_text())
    log = []
    for c in rows:
        if c["label"] == "skip": continue
        old = c["claim"]
        c["claim"] = clean(c["claim"])
        if c["claim"] != old: log.append((c["claim_id"], "cleaned"))
        if c["claim"].rstrip().endswith(":"):
            c.update(label="skip", page=None, quote=None, evidence_in=None); log.append((c["claim_id"], "heading -> skip"))
        elif META.search(c["claim"]):
            c.update(label="skip", page=None, quote=None, evidence_in=None); log.append((c["claim_id"], "meta -> skip"))
    V2.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    for cid, what in log: print(f"{cid:10} {what}")
    print(len(log), "changes ->", V2, "\nRead the meta -> skip lines: undo any that is a real claim about the world.")

def norm(t): return re.sub(r"\s+", " ", t).strip().lower()
NUM = re.compile(r"\d+(?:[.,]\d+)?")

def check(cat, path=V2):
    from app.vidore.gen import page_text
    text, rows, bad = page_text(cat), json.loads(Path(path).read_text()), []
    for c in rows:
        if c["label"] not in ("supported", "contradicted"): continue
        if c["page"] not in c["pages"]: bad.append((c["claim_id"], "no page / page not in the 5")); continue
        if c["evidence_in"] == "text":
            if not c["quote"] or norm(c["quote"]) not in norm(text.get(c["page"], "")):
                bad.append((c["claim_id"], "quote not in page text"))
            elif c["label"] == "supported":
                miss = {n for n in NUM.findall(c["claim"]) if not 1900 <= float(n.replace(",", ".")) <= 2100} \
                       - set(NUM.findall(c["quote"]))
                if miss: bad.append((c["claim_id"], f"numbers not in quote: {sorted(miss)}"))
    for cid, why in bad: print(f"{cid:10} {why}")
    print(len(bad), "rows to fix  (0 = done)")



if __name__ == "__main__":
    # fix()
    cat = Catalog.load()
    check(cat)