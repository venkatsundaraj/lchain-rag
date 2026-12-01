import json, argparse, torch
from PIL import Image
from colpali_engine.models import ColIdefics3, ColIdefics3Processor
from app.vidore.loader import Catalog, DATA, RUNS, score_run, save_run, print_report
from app.vidore.retriever import load_eval_queries

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="colsmol_fullres_page")
ap.add_argument("--emb", default="colsmol_fullres_embs.pt")
args = ap.parse_args()

MODEL, RUN_NAME, K, BATCH = "vidore/colSmol-256M", args.run, 20, 1
PAGES, EMB = DATA / "pages", DATA / args.emb

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = ColIdefics3.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev).eval()
proc = ColIdefics3Processor.from_pretrained(MODEL)

cat = Catalog.load()
cids = sorted(int(p.stem) for p in PAGES.glob("*.png"))
assert len(cids) == 1110, len(cids)

# ---- index pages (resumable; full resolution, no thumbnail) ----
embs = torch.load(EMB) if EMB.exists() else {}
todo = [c for c in cids if c not in embs]
print(f"{len(embs)} cached, {len(todo)} to embed on {dev}")
for i in range(0, len(todo), BATCH):
    b = todo[i:i+BATCH]
    imgs = [Image.open(PAGES / f"{c}.png").convert("RGB") for c in b]
    with torch.no_grad():
        out = model(**proc.process_images(imgs).to(dev)).cpu()
    for c, e in zip(b, out): embs[c] = e.half()
    if (i // BATCH) % 25 == 0:
        torch.save(embs, EMB); print(f"  {len(embs)}/{len(cids)}")
torch.save(embs, EMB)

# ---- queries (same 318 English as every other run) ----
qs = cat.queries
qids, qfilter = load_eval_queries(cat)
with torch.no_grad():
    qe = [model(**proc.process_queries([qs[q]["query"] for q in qids[i:i+BATCH]]).to(dev)).cpu()
          for i in range(0, len(qids), BATCH)]

page_list = [embs[c].float() for c in cids]
rows = []
for j, q in enumerate(qids):
    s = proc.score_multi_vector([qe[j // BATCH][j % BATCH]], page_list)[0]
    top = torch.topk(s, K).indices.tolist()
    rows.append({"query_id": q, "ranked": [str(cids[t]) for t in top]})

assert len(rows) == 318, len(rows)
top5 = {tuple(r["ranked"][:5]) for r in rows}
assert len(top5) > len(rows) // 2, "same pages for every query"

config = {"name": RUN_NAME, "retriever": "visual", "model": MODEL, "k": K,
          "resolution": "full", "device": dev, "query_filter": qfilter}
(RUNS / f"{RUN_NAME}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
res = score_run(rows, cat, config=config)
print_report(res); print("saved:", save_run(res, RUN_NAME))