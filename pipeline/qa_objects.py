"""Day 7. Quality per object, not per image, and how sure a small sample can make you.
python pipeline/qa_objects.py exports/golden.zip exports/work_a.zip    -> object-qa.csv
python pipeline/qa_objects.py agree exports/work_a.zip exports/work_a_again.zip
"""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import load
from pipeline.lib import iou, match, rng, write_csv


def objects(ref, test):
    rows = []
    for n in sorted(set(ref) & set(test)):
        r, t = ref[n]["boxes"], test[n]["boxes"]
        pairs, missed, extra = match(r, t, 0.5)
        for i, j in pairs:
            q = iou(r[i]["box"], t[j]["box"])
            rows.append({"image": n, "result": "ok" if q >= 0.75 else "loose", "label": r[i]["label"], "iou": round(q, 3),
                         "area": round(r[i]["box"][2] * r[i]["box"][3])})
        for i in missed:
            wrong = any(iou(r[i]["box"], t[j]["box"]) >= 0.5 for j in extra)
            rows.append({"image": n, "result": "wrong_class" if wrong else "missing", "label": r[i]["label"], "iou": "",
                         "area": round(r[i]["box"][2] * r[i]["box"][3])})
        for j in extra:
            if not any(iou(r[i]["box"], t[j]["box"]) >= 0.5 for i in missed):
                rows.append({"image": n, "result": "extra", "label": t[j]["label"], "iou": "", "area": round(t[j]["box"][2] * t[j]["box"][3])})
    return rows


def f1(rows, at=0.5):
    good = sum(r["iou"] != "" and r["iou"] >= at for r in rows)
    boxes = [r for r in rows if r["result"] != "extra"], [r for r in rows if r["result"] not in ("missing",)]
    total = len(boxes[0]) + len(boxes[1])
    return round(2 * good / total, 3) if total else None


def interval(rows, times=1000):
    """Resample whole images, because boxes in one image are not independent. 95% range."""
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    names, r = sorted(by), rng(0)
    scores = sorted(f1([x for n in r.choices(names, k=len(names)) for x in by[n]]) or 0.0 for _ in range(times))
    return scores[int(times * 0.025)], scores[int(times * 0.975)]


if __name__ == "__main__":
    a, b = [load(p)["images"] for p in sys.argv[-2:]]
    rows = objects(a, b)
    if not rows:
        raise SystemExit("no shared images with boxes")
    count = {k: sum(r["result"] == k for r in rows) for k in ("ok", "loose", "missing", "extra", "wrong_class")}
    low, high = interval(rows)
    print(f"images {len(set(a) & set(b))}  objects {len(rows)}  {count}")
    print("F1 at IoU 0.5 / 0.75 / 0.9:", f1(rows), f1(rows, 0.75), f1(rows, 0.9))
    print(f"95% range of F1 at 0.5: {low} to {high}")
    if "agree" not in sys.argv:
        write_csv("object-qa.csv", rows, ["image", "result", "label", "iou", "area"])
        print("object-qa.csv written")
