"""Day 13. CLIP embeddings for the pool, plus a text search.
python roadmap/d13_embed.py
python roadmap/d13_embed.py "person at night"
"""
import sys
from pathlib import Path

import fiftyone as fo
import fiftyone.brain as fob
import fiftyone.zoo as foz
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import read_json, write_json

ds, dev = fo.load_dataset("quickstart"), set(read_json("splits.json")["dev"])
view = ds.select([s.id for s in ds if Path(s.filepath).name in dev])
KEY = "clip_dev"
if KEY not in ds.list_brain_runs():
    model = foz.load_zoo_model("clip-vit-base32-torch")
    emb = view.compute_embeddings(model)
    np.save("lab/emb.npy", emb)
    write_json("lab/emb_names.json", [Path(p).name for p in view.values("filepath")])
    fob.compute_similarity(view, embeddings=emb, model="clip-vit-base32-torch", brain_key=KEY)
    print("lab/emb.npy", emb.shape)
if len(sys.argv) > 1:
    top = view.sort_by_similarity(sys.argv[1], k=10, brain_key=KEY)
    print("\n".join(Path(p).name for p in top.values("filepath")))
    print("open http://localhost:5151  (stop with Ctrl+C)")
    fo.launch_app(top).wait(-1)
