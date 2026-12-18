"""B5 (run 6): does giving the judge the PAGE IMAGE catch what page text cannot?

Three groups, one run each, same judge (Sonnet) and the run-4 rules plus one rule for images:
  A  hand_image : your hand claims marked image_only that have a page (gold page text + gold page image)
                  -> compare with your label
  B  missed     : every e2e claim of the 7 false answers missed for chart/table reasons
                  (16, 95, 217, 233, 293 chart; 54, 199 headerless table)
                  evidence = run 5's retrieved text windows + images of those evidence pages (max 2)
                  -> does any claim turn contradicted? (= answer newly caught)
  C  control    : e2e claims from CORRECT chart answers (first 20 claims), same evidence as B
                  -> do images create false alarms (supported -> contradicted)?

usage (pass cat as gen.py builds it):
  from app.vidore.b4.b5 import run, score
  run(cat)      # first call: PILOT claims, prints tokens; call again to finish
  score()

Write your prediction first: how many of the 7 answers in B get caught, and how many control claims flip.
"""
import base64, json, re
from collections import Counter, defaultdict
from pathlib import Path
from app.vidore.loader import Catalog
import anthropic
from app.config import settings
from app.vidore.b4 import judge_verify as vj
from app.vidore.b4 import e2e

GEN = Path("vidore_gen")
PROMPT_VERSION = vj.PROMPT_VERSION + "img"
OUT = GEN / f"b4_b5_image_{vj.MODEL}_{PROMPT_VERSION}.jsonl"
MISSED = ["16", "95", "217", "233", "293", "54", "199"]
CONTROL_N, MAX_IMAGES, PILOT = 20, 2, 10

SYSTEM = vj.SYSTEM.replace("Call record_verdict exactly once.", """9. IMAGES: page images are evidence too. Read a value from a chart or table only when its axis, legend, \
column header or label makes clear which country, year, group and measure it belongs to. If you cannot read it \
with confidence, treat that part as not settled. When the deciding words come from an image, copy the label and \
value you read into quote.

Call record_verdict exactly once.""")


def image_block(cat, cid):
    """Reuse gen.img_part (OpenAI data URL) and convert it to an Anthropic image block."""
    from app.vidore.gen import img_part
    url = img_part(cid)["image_url"]["url"]                    # data:image/png;base64,....
    mtype, data = re.match(r"data:(image/\w+);base64,(.*)", url, re.S).groups()
    return {"type": "image", "source": {"type": "base64", "media_type": mtype, "data": data}}


def build_items(cat):
    from app.vidore.gen import page_text
    text = page_text(cat)
    items = []
    # A: hand image_only claims with a page
    prior_r4 = json.loads((GEN / f"b4_verify_retrieved_{vj.MODEL}_{vj.PROMPT_VERSION}_final.json").read_text())["final"]
    for c in vj.load_claims("retrieved"):
        if c.get("evidence_in") == "image_only" and c.get("page"):
            items.append({"group": "A_hand_image", "claim_id": c["claim_id"], "query_id": str(c["query_id"]),
                          "claim": c["claim"], "gold": c["label"], "prior": prior_r4.get(c["claim_id"]),
                          "ev_text": text.get(c["page"], "")[:vj.MAX_CHARS], "ev_pages": [c["page"]]})
    # B and C: e2e claims with run 5's evidence
    claims, _ = e2e.load_claims()
    verd = {r["claim_id"]: r for r in map(json.loads, e2e.OUT.read_text().splitlines()) if r}
    evid = vj.retrieved_evidence(text, [{**c, "kind": "e2e"} for c in claims])     # same index as run 5
    groups = e2e.b1b_groups()
    control_q = sorted({c["query_id"] for c in claims if c["bucket"] == "chart" and groups.get(c["query_id"]) == "correct"},
                       key=int)
    n_control = 0
    for c in claims:
        q = c["query_id"]
        if q in MISSED: g = "B_missed"
        elif q in control_q and n_control < CONTROL_N: g = "C_control"; n_control += 1
        else: continue
        ev_text, ev_pages = evid[c["claim_id"]]
        items.append({"group": g, "claim_id": c["claim_id"], "query_id": q, "claim": c["claim"],
                      "gold": None, "prior": verd[c["claim_id"]]["judge"], "ev_text": ev_text,
                      "ev_pages": list(dict.fromkeys(ev_pages))})
    print(dict(Counter(i["group"] for i in items)), "items")
    return items


def judge(client, claim, ev_text, images):
    content = [{"type": "text", "text": f"CLAIM:\n{claim}\n\nEVIDENCE (text):\n{ev_text}\n\nEVIDENCE (page images follow):"}]
    content += images
    tin = tout = 0
    for attempt in range(1, vj.MAX_TRIES + 1):
        r = client.messages.create(model=vj.MODEL, max_tokens=1024, system=SYSTEM, tools=[vj.TOOL],
                                   tool_choice={"type": "auto"}, messages=[{"role": "user", "content": content}])
        tin, tout = tin + r.usage.input_tokens, tout + r.usage.output_tokens
        use = [b for b in r.content if b.type == "tool_use" and b.name == "record_verdict"]
        if use and use[0].input.get("label") in vj.LABELS:
            return use[0].input, tin, tout, attempt
    return None, tin, tout, vj.MAX_TRIES


def run(cat):
    items = build_items(cat)
    done = {json.loads(l)["claim_id"] for l in OUT.read_text().splitlines() if l.strip()} if OUT.exists() else set()
    todo = [i for i in items if i["claim_id"] not in done]
    pilot = not done
    if pilot: todo = todo[:PILOT]
    print(f"{len(done)} done, {len(todo)} this call -> {OUT.name}")
    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    tin_all = tout_all = 0
    with OUT.open("a") as f:
        for n, it in enumerate(todo, 1):
            imgs = [image_block(cat, p) for p in it["ev_pages"][:MAX_IMAGES]]
            v, tin, tout, attempts = judge(client, it["claim"], it["ev_text"], imgs)
            tin_all, tout_all = tin_all + tin, tout_all + tout
            row = {k: it[k] for k in ("group", "claim_id", "query_id", "claim", "gold", "prior")}
            row.update({"image_pages": it["ev_pages"][:MAX_IMAGES], "judge": v["label"] if v else "no_verdict",
                        "quote": v.get("quote", "") if v else "", "reason": v.get("reason", "") if v else "",
                        "attempts": attempts, "input_tokens": tin, "output_tokens": tout,
                        "config": {"model": vj.MODEL, "prompt": PROMPT_VERSION, "max_images": MAX_IMAGES}})
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            print(f"  {n}/{len(todo)} {it['group']:13} {it['claim_id']:10} prior {str(it['prior']):12} -> {row['judge']}")
    k = max(len(todo), 1)
    print(f"\ntokens this call: {tin_all} in / {tout_all} out; per claim {tin_all // k} / {tout_all // k}")
    if vj.PRICE_IN and vj.PRICE_OUT:
        print(f"cost per claim ${(tin_all * vj.PRICE_IN + tout_all * vj.PRICE_OUT) / 1e6 / k:.4f}")
    if pilot and len(items) > len(todo): print("PILOT done. Read the rows, then call run() again.")


def score():
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for r in rows: by[r["group"]].append(r)
    print(f"{len(rows)} rows")
    for g in ("A_hand_image", "B_missed", "C_control"):
        rs = by.get(g, [])
        if not rs: continue
        print(f"\n{g} ({len(rs)} claims): prior -> with image")
        for (a, b), n in sorted(Counter((r["prior"], r["judge"]) for r in rs).items(), key=str):
            print(f"  {str(a):13} -> {b:13} {n}")
    a = by.get("A_hand_image", [])
    if a:
        ok = sum(r["judge"] == r["gold"] for r in a)
        fs = sum(r["gold"] == "contradicted" and r["judge"] == "supported" for r in a)
        print(f"\nA: agree with your label {ok}/{len(a)}; contradicted judged supported {fs}")
    b = by.get("B_missed", [])
    if b:
        caught = sorted({r["query_id"] for r in b if r["judge"] == "contradicted"}, key=int)
        print(f"B: missed false answers now caught {len(caught)}/{len(MISSED)}: {caught}")
    c = by.get("C_control", [])
    if c:
        flips = [r for r in c if r["prior"] != "contradicted" and r["judge"] == "contradicted"]
        print(f"C: control claims turned contradicted (false alarms) {len(flips)}/{len(c)}")
    print("\nCHANGED VERDICTS:")
    for r in rows:
        if r["judge"] != r["prior"]:
            print(f"  {r['group']:13} {r['claim_id']:10} {str(r['prior']):12} -> {r['judge']:12} | {r['reason'][:150]}")



if __name__ == "__main__":
    cat = Catalog.load()
    run(cat)    
    score()