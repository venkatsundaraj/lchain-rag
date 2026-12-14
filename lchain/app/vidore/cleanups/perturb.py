"""B4 step 1e: synthetic contradicted claims, no model. For each supported claim with text evidence,
change one number that also appears in its quote. The quote then contradicts the claim by construction.

usage: python -m app.vidore.b4.perturb   -> vidore_gen/b4_claims_synthetic.json
"""
import json, random, re
from pathlib import Path

GEN = Path("vidore_gen")
SRC = [GEN / "b4_claims_human_v2.json", GEN / "b4_claims_human_more.json"]
OUT = GEN / "b4_claims_synthetic.json"
SEED = 7
BOUND = re.compile(r"(more than|less than|at least|at most|at or above|above|below|over|under|up to|higher than|lower than|fewer than|nearly|almost)\s*$", re.I)
NUM = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)?(?![\d])")

def shift(s, rng):
    v = float(s.replace(",", "."))
    if 1900 <= v <= 2100 and "." not in s and "," not in s: return None          # leave years alone
    if "." in s or "," in s:
        dec = len(re.split(r"[.,]", s)[1])
        d = max(0.3 * v, 1.0)
        new = round(v - d if v + d > 100 or rng.random() < 0.5 else v + d, dec)   # keep shares under 100
        out = f"{new:.{dec}f}".replace(".", "," if "," in s else ".")
    else:
        new = int(v + rng.choice([-1, 1]) * max(round(0.3 * v), 2))
        out = str(max(new, int(v) + 2) if new <= 0 else new)
    return out if out != s else None

rng = random.Random(SEED)
rows = [c for p in SRC if p.exists() for c in json.loads(p.read_text())]
synth = []
for c in rows:
    if c["label"] != "supported" or c["evidence_in"] != "text": continue
    hits = [m for m in NUM.finditer(c["claim"]) if m.group() in c["quote"]]
    for m in hits:
        pre, post = c["claim"][:m.start()], c["claim"][m.end():]
        if pre[-1:].isalpha() or pre[-1:] in "-/" : continue                       # C189, EU-27, Principle labels
        if BOUND.search(pre): continue                                            # "more than 15%": shifting a bound is not a contradiction
        new = shift(m.group(), rng)
        if new is None or new in c["quote"]: continue
        if float(new.replace(",", ".")) < 0 or (post.startswith("%") and float(new.replace(",", ".")) > 100): continue
        claim = c["claim"][:m.start()] + new + c["claim"][m.end():]
        synth.append({**c, "claim_id": c["claim_id"] + "_syn", "claim": claim, "label": "contradicted",
                      "synthetic": True, "source_claim": c["claim_id"], "changed": f"{m.group()} -> {new}"})
        break
OUT.write_text(json.dumps(synth, indent=1, ensure_ascii=False))
print(len(synth), "synthetic contradicted ->", OUT)
for s in synth[:5]: print(" ", s["claim_id"], s["changed"], "|", s["claim"][:90])