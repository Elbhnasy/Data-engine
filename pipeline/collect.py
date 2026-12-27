"""Day 13 and day 17. Choose the next images to label, from rareness or from a failure you proved.
python pipeline/collect.py rare                      -> rare-selection.csv, next to the difficulty score of day 13
python pipeline/collect.py from-failures small 15    -> batch 'next_small' in batches-extra.json, ready for roboflow_tools/rf_push.py
Needs lab/emb.npy from: python roadmap/d13_embed.py
"""
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import persons, read_csv, read_json, write_csv, write_json
from roadmap.d13_select import difficulty, spread

TRAITS = {"small": lambda b: b["box"][2] * b["box"][3] < 32 * 32, "large": lambda b: b["box"][2] * b["box"][3] > 96 * 96,
          "any": lambda b: True}


def rareness(emb, k=5):
    """Mean cosine distance to the k nearest images. High = few images look like this one."""
    d = 1 - emb @ emb.T
    np.fill_diagonal(d, np.inf)
    return np.sort(d, axis=1)[:, :k].mean(axis=1)


def pool():
    names, emb = read_json("lab/emb_names.json"), np.load("lab/emb.npy")
    dev = set(read_json("splits.json")["dev"])
    assert set(names) <= dev, "embeddings contain images outside dev"
    return names, emb / np.linalg.norm(emb, axis=1, keepdims=True)


def used():
    files = [f for f in ("batches.json", "batches-extra.json") if Path(f).exists()]
    exam = {n for n, s in read_json("rf-splits.json")["split"].items() if s == "valid"}  # never train on the exam
    return exam | {n for f in files for b in read_json(f).values() for n in b} | {r["image"] for r in read_csv("records/audit.csv")}


def from_failures(names, emb, failures, trait, busy, count):
    bad = [f["image"] for f in failures if any(TRAITS[trait](b) for b in f["missed"])]
    if not bad:
        raise SystemExit(f"no failure has the trait '{trait}'")
    near = (emb @ emb[[names.index(n) for n in bad]].T).max(axis=1)
    free = [i for i in np.argsort(-near) if names[i] not in busy][: count * 3]
    if not free:
        raise SystemExit("every image is already in a batch")
    return [names[free[i]] for i in spread(emb[free], 0, count)], bad  # similar to the failures, but not to each other


if __name__ == "__main__":
    names, emb = pool()
    if sys.argv[1] == "rare":
        pred, rare = read_json("data/pred.json"), rareness(emb)
        rows = [{"image": names[i], "rareness": round(float(rare[i]), 4), "difficulty": round(difficulty(pred[names[i]]), 2),
                 "people": len(persons(pred[names[i]], 0.5)), "useful": ""} for i in np.argsort(-rare)[:15]]
        write_csv("rare-selection.csv", rows, ["image", "rareness", "difficulty", "people", "useful"])
        hard = set(sorted(names, key=lambda n: -difficulty(pred[n]))[:15])
        print(f"rare-selection.csv: 15 images, {len(hard & {r['image'] for r in rows})} of them are also in the 15 hardest")
    else:
        trait, count = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 15
        picked, bad = from_failures(names, emb, read_json("baseline.json")["failures"], trait, used(), count)
        extra = read_json("batches-extra.json") if Path("batches-extra.json").exists() else {}
        write_json("batches-extra.json", {**extra, f"next_{trait}": picked})
        print(f"next_{trait}: {len(picked)} images, close to {len(bad)} failures. Send: python roboflow_tools/rf_push.py next_{trait} --no-labels")
