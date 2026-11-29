import json, sys, torch
from pathlib import Path
from PIL import Image
from colpali_engine.models import ColIdefics3, ColIdefics3Processor
from app.vidore.loader import Catalog, DATA, score_run, save_run, print_report

MODEL, RUN_NAME, K, BATCH = "vidore/colSmol-256M", "colsmol_page", 20, 4
PAGES, EMB = DATA / "pages", DATA / "colsmol_embs.pt"

dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = ColIdefics3.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev).eval()
proc = ColIdefics3Processor.from_pretrained(MODEL)

cat = Catalog()
cids = sorted(int(p.stem) for p in PAGES.glob("*.png"))
assert len(cids) == 1110, len(cids)

# ---- index pages (saved, resumable) ----
embs = torch.load(EMB) if EMB.exists() else {}
todo = [c for c in cids if c not in embs]
print(f"{len(embs)} cached, {len(todo)} to embed on {dev}")
for i in range(0, len(todo), BATCH):
    b = todo[i:i+BATCH]
    imgs = [Image.open(PAGES / f"{c}.png").convert("RGB") for c in b]
    with torch.no_grad():
        out = model(**proc.process_images(imgs).to(dev)).cpu()
    for c, e in zip(b, out): embs[c] = e
    if (i // BATCH) % 25 == 0:
        torch.save(embs, EMB); print(f"  {len(embs)}/{len(cids)}")
torch.save(embs, EMB)

# ---- queries ----
qs = cat.queries                      # {qid: text}, as in bm25.py
qids = list(qs)
with torch.no_grad():
    qe = [model(**proc.process_queries(qs[q:q+BATCH]).to(dev)).cpu()
          for q in range(0, len(qids), BATCH)]
# score_multi_vector handles ragged lengths
page_list = [embs[c] for c in cids]
rows = []
for j, q in enumerate(qids):
    s = proc.score_multi_vector([qe[j // BATCH][j % BATCH]], page_list)[0]
    top = torch.topk(s, K).indices.tolist()
    rows.append({"query_id": q, "ranked": [cids[t] for t in top]})

top5 = {tuple(r["ranked"][:5]) for r in rows}
assert len(top5) > len(rows) // 2, "same pages for every query"

config = {"name": RUN_NAME, "retriever": "visual", "model": MODEL, "k": K, "device": dev}
# ↓ copy the last lines of bm25.py here (score_run / save_run / print_report) so the
#   file format is identical to every other run