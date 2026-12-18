"""B4 run 2: evidence retrieval for each hand claim over its answer's 5 pages. No model, free.

usage (pass cat as gen.py builds it):
  from app.vidore.b4.evidence import main; main(cat)

What it does
  1. Splits every page into overlapping passages (PASS_SENTS sentences, stride STRIDE).
  2. For each claim, scores the passages of that answer's 5 pages with BM25 (IDF from all passages of all pages
     in scope, so it is stable), query = the claim text.
  3. Scores against your hand labels: did the top-k passages contain your quote (quote hit@k), and was the top
     passage on your page (page hit@1)? Baseline for comparison: the page the answer itself cited for that sentence.
  4. Saves the top-K passages per claim: run 4 (judge with retrieved evidence) reads this file.

Scope: supported + contradicted claims with text evidence (image_only cannot be found in page text; counted apart).
Write your prediction first: page hit@1, quote hit@3, and whether synthetic claims (one number changed) score
lower than their supported originals.
"""
import hashlib, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from app.vidore.loader import Catalog

GEN = Path("vidore_gen")
FROZEN = {"human": GEN / "b4_claims_human_v2.json", "more": GEN / "b4_claims_human_more.json",
          "synthetic": GEN / "b4_claims_synthetic.json"}
SHA = GEN / "b4_claims_FROZEN.sha256"
EXCL = GEN / "b4_claims_exclusions.json"
PASS_SENTS, STRIDE, K = 3, 2, 5           # passage = 3 sentences, step 2; keep top 5
K1, B = 1.5, 0.75                          # BM25 defaults
QUOTE_MATCH = 0.8                          # share of quote tokens a passage must hold to count as a hit
SCORING = "s2"                             # s1: quote inside one passage; s2: also counts passage + its neighbours
STOP = set("a an the is are was were be been it its in on of to for with and or as that this by at from "
           "which their than more also has have had".split())


def norm(t): return re.sub(r"\s+", " ", t).strip().lower()
def toks(t):
    t = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", t.lower())          # 859 000 -> 859000
    t = re.sub(r"(\w)-\s+(\w)", r"\1\2", t)                       # re- versed -> reversed (pdf hyphenation)
    return [w for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", t) if w not in STOP]


def passages(page_txt):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", page_txt) if len(s.strip()) > 20]
    if not sents: return [page_txt[:600]] if page_txt.strip() else []
    return [" ".join(sents[i:i + PASS_SENTS]) for i in range(0, len(sents), STRIDE)]   # same split as label_claims.py


def check_frozen():
    if not SHA.exists(): print("warning: no checksum file"); return
    for line in SHA.read_text().splitlines():
        digest, name = line.split()
        p = GEN / name
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            sys.exit(f"STOP: {name} changed since it was frozen")
    print("frozen files verified")


def load_claims():
    excl = json.loads(EXCL.read_text()) if EXCL.exists() else {}
    rows, skipped = [], Counter()
    for kind, p in FROZEN.items():
        for c in json.loads(p.read_text()):
            if c["claim_id"] in excl: skipped["excluded"] += 1; continue
            if c["label"] not in ("supported", "contradicted"): continue
            if c.get("evidence_in") != "text" or not c.get("page") or not c.get("quote"):
                skipped["image_only_or_no_quote"] += 1; continue
            kind2 = "synthetic" if c.get("synthetic") else ("natural_contra" if c["label"] == "contradicted" else "supported")
            rows.append({**c, "kind": kind2})
    print(f"{len(rows)} claims in scope; skipped {dict(skipped)}")
    return rows


def cited_page(sentence):
    m = re.findall(r"\[p(\d+)\]", sentence or "")
    return m[0] if m else None


def run(text, claims):
    pages = sorted({p for c in claims for p in c["pages"]})
    index = [(p, psg, toks(psg)) for p in pages for psg in passages(text.get(p, ""))]
    df = Counter(w for _, _, t in index for w in set(t))
    N = len(index); avgdl = sum(len(t) for _, _, t in index) / max(N, 1)
    idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    by_page = defaultdict(list)
    for p, psg, t in index: by_page[p].append((psg, t, Counter(t)))

    def window(p, i):                       # passage i with the passages before and after it on the same page
        ps = by_page[p]
        return " ".join(ps[j][0] for j in range(max(i - 1, 0), min(i + 2, len(ps))))

    def bm25(q, t, tf):
        return sum(idf.get(w, 0) * tf[w] * (K1 + 1) / (tf[w] + K1 * (1 - B + B * len(t) / avgdl)) for w in q if w in tf)

    def holds(psg, quote):
        if norm(quote) in norm(psg): return True
        qt = set(toks(quote))
        return bool(qt) and len(qt & set(toks(psg))) / len(qt) >= QUOTE_MATCH

    out, res = [], defaultdict(Counter)
    for c in claims:
        q = toks(c["claim"])
        scored = sorted(((bm25(q, t, tf), p, i, psg) for p in c["pages"] for i, (psg, t, tf) in enumerate(by_page[p])),
                        reverse=True)[:K]
        strict = next((r + 1 for r, (_, p, i, psg) in enumerate(scored) if p == c["page"] and holds(psg, c["quote"])), None)
        hit_rank = next((r + 1 for r, (_, p, i, psg) in enumerate(scored)
                         if p == c["page"] and holds(window(p, i), c["quote"])), None)
        cp = cited_page(c.get("sentence"))
        r = {"page@1": bool(scored) and scored[0][1] == c["page"],
             "quote@1": hit_rank == 1, "quote@3": bool(hit_rank and hit_rank <= 3), "quote@5": hit_rank is not None,
             "s1_quote@3": bool(strict and strict <= 3),
             "cited_page_ok": cp == c["page"] if cp else None}
        for key in ("ALL", c["kind"], c["bucket"]):
            res[key]["n"] += 1
            for m, v in r.items():
                if v: res[key][m] += 1
            if r["cited_page_ok"] is not None: res[key]["cited_n"] += 1
        out.append({"claim_id": c["claim_id"], "kind": c["kind"], "label": c["label"], "bucket": c["bucket"],
                    "claim": c["claim"], "gold_page": c["page"], "gold_quote": c["quote"], "hit_rank": hit_rank,
                    "strict_rank": strict, **r,
                    "top": [{"page": p, "passage_idx": i, "score": round(s, 3), "text": psg,
                             "window": window(p, i)} for s, p, i, psg in scored]})
    return out, res


def report(out, res):
    cols = ["page@1", "s1_quote@3", "quote@1", "quote@3", "quote@5"]
    print(f"\nscoring {SCORING}: quote@k counts passage + neighbours; s1_quote@3 = old strict score, for comparison")
    print(f"\n{'':16}{'n':>5}" + "".join(f"{c:>12}" for c in cols) + f"{'cited page ok':>16}")
    for key in ["ALL", "supported", "natural_contra", "synthetic", "chart", "table", "text", "other"]:
        r = res.get(key)
        if not r: continue
        n = r["n"]
        cited = f"{r['cited_page_ok']}/{r['cited_n']}" if r["cited_n"] else "-"
        print(f"{key:16}{n:>5}" + "".join(f"{r[c] / n:>12.0%}" for c in cols) + f"{cited:>16}")
    misses = [o for o in out if not o["quote@5"]]
    print(f"\nNOT IN TOP {K} ({len(misses)}):")
    for o in misses:
        top = o["top"][0] if o["top"] else {"page": "-", "text": ""}
        print(f"  {o['claim_id']} [{o['kind']}] gold p{o['gold_page']} | top p{top['page']}\n"
              f"    claim: {o['claim'][:140]}\n    quote: {o['gold_quote'][:140]}\n    top:   {top['text'][:140]}")


def main(cat):
    from app.vidore.gen import page_text
    check_frozen()
    claims = load_claims()
    out, res = run(page_text(cat), claims)
    report(out, res)
    path = GEN / f"b4_evidence_bm25_p{PASS_SENTS}s{STRIDE}_k{K}_{SCORING}.json"   # new name: run-2 file is kept
    path.write_text(json.dumps({"config": {"passage_sents": PASS_SENTS, "stride": STRIDE, "k": K, "k1": K1, "b": B,
                                           "quote_match": QUOTE_MATCH, "scoring": SCORING},
                                "summary": {k: dict(v) for k, v in res.items()}, "rows": out},
                               indent=1, ensure_ascii=False))
    print("\nsaved:", path)
if __name__ =="__main__":
    cat = Catalog.load()
    main(cat)