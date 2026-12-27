"""Day 12. Read records/label-cost.csv and compare the two ways of labeling."""
import sys
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import read_csv


def summary(rows):
    g = defaultdict(lambda: {"images": 0, "accepted": 0, "seconds": 0.0, "errors_left": 0})
    for r in rows:
        s = g[r["method"]]
        s["images"] += 1
        s["accepted"] += r["accepted"] == "yes"
        s["seconds"] += float(r["seconds"])
        s["errors_left"] += int(r["errors_left"] or 0)
    for s in g.values():
        s["sec_per_accepted"] = round(s["seconds"] / s["accepted"], 1) if s["accepted"] else None
    return dict(g)


if __name__ == "__main__":
    for method, s in summary(read_csv("records/label-cost.csv")).items():
        print(method.ljust(7), s)
