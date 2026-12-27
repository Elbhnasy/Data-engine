"""Day 3. find: list look-alike pairs   |   apply: write splits.json   |   video: the leakage demo"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, read_csv, read_json, write_csv, write_json

PAIRS = "near_pairs.csv"


def dhash(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8)), dtype=int)
    return (a[:, 1:] > a[:, :-1]).ravel()


def find(limit=12):
    split = read_json("data/split.json")
    h = {n: dhash(IMAGES / n) for k in split for n in split[k]}
    rows = [{"distance": int((h[a] != h[b]).sum()), "dev": a, "holdout": b, "decision": ""}
            for a in split["dev"] for b in split["holdout"]]
    rows.sort(key=lambda r: (r["distance"], r["dev"], r["holdout"]))
    rows = [r for r in rows if r["distance"] <= limit] or rows[:5]
    write_csv(PAIRS, rows[:20], ["distance", "dev", "holdout", "decision"])
    print(f"{PAIRS}: {len(rows[:20])} pairs. Write same / different / unsure in 'decision'.")


def apply():
    split, rows = read_json("data/split.json"), read_csv(PAIRS)
    empty = [r for r in rows if r["decision"] not in ("same", "different", "unsure")]
    if empty:
        raise SystemExit(f"{len(empty)} pairs still need a decision in {PAIRS}")
    moved = sorted({r["dev"] for r in rows if r["decision"] == "same"})
    group = {n: n for k in split for n in split[k]}
    for r in rows:
        if r["decision"] == "same":
            group[r["dev"]] = group[r["holdout"]]
    dev = [n for n in split["dev"] if n not in moved]
    assert not {group[n] for n in dev} & {group[n] for n in split["holdout"]}
    write_json("splits.json", {"dev": dev, "holdout": split["holdout"], "excluded": moved,
                               "group_id": group, "unsure": [r for r in rows if r["decision"] == "unsure"]})
    print(f"splits.json: dev {len(dev)}, holdout {len(split['holdout'])}, excluded {len(moved)}, shared groups 0")


def video():
    from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
    frames = sorted(Path("data/frames").glob("*/*.jpg"))
    if not frames:
        raise SystemExit("run: python roadmap/d03_clips.py")
    groups = [p.parent.name for p in frames]
    for name, s in (("random split", ShuffleSplit), ("group split ", GroupShuffleSplit)):
        train, test = next(s(n_splits=1, test_size=0.5, random_state=0).split(frames, groups=groups))
        shared = {groups[i] for i in train} & {groups[i] for i in test}
        print(f"{name}: videos in both sides = {len(shared)} {sorted(shared)}")


if __name__ == "__main__":
    {"find": find, "apply": apply, "video": video}[sys.argv[1]]()
