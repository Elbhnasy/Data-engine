"""Day 17. python roadmap/d17_holdout.py  -> holdout-review.csv      python roadmap/d17_holdout.py report"""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import draw, persons, read_csv, read_json, rng, write_csv
from roadmap.d13_select import difficulty

if "report" in sys.argv:
    rows = read_csv("holdout-review.csv")
    if any(r["cause"] == "" for r in rows):
        raise SystemExit("fill 'cause' for every row: ok / model / label / policy")
    for m in ("ranked", "random"):
        mine = [r for r in rows if r[m] == "1"]
        print(f"{m}: {sum(r['cause'] != 'ok' for r in mine)} problems in {len(mine)} images")
elif Path("holdout-review.csv").exists():
    raise SystemExit("holdout-review.csv already exists. The holdout is opened once.")
else:
    names, gt, pred = read_json("splits.json")["holdout"], read_json("data/gt.json"), read_json("data/pred.json")
    ranked = sorted(names, key=lambda n: (-difficulty(pred[n]), n))[:10]
    rand = rng().sample(sorted(names), 10)
    union = sorted(set(ranked) | set(rand))
    rng(1).shuffle(union)
    write_csv("holdout-review.csv", [{"image": n, "ranked": int(n in ranked), "random": int(n in rand)} for n in union],
              ["image", "ranked", "random", "cause", "note"])
    for n in union:
        draw(n, [(persons(gt[n]), "lime"), (persons(pred[n], 0.5), "orange")], f"lab/holdout/{n}")
    print(f"holdout-review.csv: {len(union)} images, {20 - len(union)} overlaps. Look at lab/holdout/")
