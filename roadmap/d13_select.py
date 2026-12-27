"""Day 13. python roadmap/d13_select.py  -> selection.csv      python roadmap/d13_select.py report"""
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import draw, persons, read_csv, read_json, rng, write_csv

BUDGET, FIELDS = 15, ["image", "random", "diverse", "hard_mix", "difficulty", "confirmed_errors", "seconds"]


def difficulty(boxes, cut=0.5):
    """1 = the model is right on the decision line, 0 = far from it. No person predictions -> 0."""
    return max((1 - abs(b["score"] - cut) / 0.5 for b in persons(boxes)), default=0.0)


def spread(emb, start, count):
    """Farthest-point picking: each new image is the one least like those already picked."""
    chosen, near = [], np.full(len(emb), np.inf)
    i = start
    for _ in range(min(count, len(emb))):
        chosen.append(i)
        near = np.minimum(near, 1 - emb @ emb[i])
        near[chosen] = -1
        i = int(near.argmax())
    return chosen


def choose(names, emb, pred):
    r = rng()
    hard = sorted(names, key=lambda n: (-difficulty(pred[n]), n))[:10]
    rest = [i for i, n in enumerate(names) if n not in hard]
    empty = [i for i in rest if not persons(pred[names[i]])]
    start = rest.index(r.choice(empty)) if empty else 0        # keep a place for "model saw nobody"
    extra = [names[rest[i]] for i in spread(emb[rest], start, 5)]
    return {"random": r.sample(names, BUDGET),
            "diverse": [names[i] for i in spread(emb, r.randrange(len(names)), BUDGET)],
            "hard_mix": hard + extra}


def report():
    rows = read_csv("selection.csv")
    if any(r["confirmed_errors"] == "" or r["seconds"] == "" for r in rows):
        raise SystemExit("fill confirmed_errors and seconds for every row first")
    for m in ("random", "diverse", "hard_mix"):
        mine = [r for r in rows if r[m] == "1"]
        err, sec = sum(int(r["confirmed_errors"]) for r in mine), sum(float(r["seconds"]) for r in mine)
        print(f"{m.ljust(9)} images {len(mine)}  errors {err}  errors/hour {err / sec * 3600 if sec else 0:.1f}")


if __name__ == "__main__":
    if "report" in sys.argv:
        report()
    elif Path("selection.csv").exists():
        raise SystemExit("selection.csv already exists")
    else:
        used = {n for b in read_json("batches.json").values() for n in b} | {r["image"] for r in read_csv("records/audit.csv")}
        all_names, emb, pred = read_json("lab/emb_names.json"), np.load("lab/emb.npy"), read_json("data/pred.json")
        keep = [i for i, n in enumerate(all_names) if n not in used]
        emb = emb[keep] / np.linalg.norm(emb[keep], axis=1, keepdims=True)
        names = [all_names[i] for i in keep]
        lists = choose(names, emb, pred)
        union = sorted(set().union(*lists.values()))
        rng(1).shuffle(union)  # hide which method picked the image
        write_csv("selection.csv", [{"image": n, **{m: int(n in v) for m, v in lists.items()},
                                     "difficulty": round(difficulty(pred[n]), 2)} for n in union], FIELDS)
        gt = read_json("data/gt.json")
        for n in union:
            draw(n, [(persons(gt[n]), "lime"), (persons(pred[n], 0.5), "orange")], f"lab/selection/{n}")
        print(f"selection.csv: {len(union)} images to review once, {45 - len(union)} overlaps. Look at lab/selection/")
