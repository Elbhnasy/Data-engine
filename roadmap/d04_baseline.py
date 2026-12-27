"""Day 4. Person only, fixed thresholds, one-to-one matching. Writes baseline.json and failures/."""
import shutil
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import draw, match, persons, read_json, write_json

CONF, IOU, SMALL = 0.5, 0.5, 32 * 32  # SMALL: box area in pixels


def inside(pred, crowd):
    """Share of the prediction that falls inside a crowd box."""
    x = min(pred[0] + pred[2], crowd[0] + crowd[2]) - max(pred[0], crowd[0])
    y = min(pred[1] + pred[3], crowd[1] + crowd[3]) - max(pred[1], crowd[1])
    return max(x, 0) * max(y, 0) / (pred[2] * pred[3])


def evaluate(names, gt, pred):
    t = {"tp": 0, "fp": 0, "fn": 0, "ignored": 0}
    size = {"small": [0, 0], "other": [0, 0]}  # [found, total]
    fails = []
    for n in names:
        ref = [b for b in persons(gt[n]) if not b.get("crowd")]
        crowd = [b for b in persons(gt[n]) if b.get("crowd")]
        test = persons(pred[n], CONF)
        pairs, missed, extra = match(ref, test, IOU)
        keep = [j for j in extra if not any(inside(test[j]["box"], c["box"]) >= 0.5 for c in crowd)]
        t["tp"] += len(pairs); t["fn"] += len(missed); t["fp"] += len(keep)
        t["ignored"] += len(extra) - len(keep)
        found = {i for i, _ in pairs}
        for i, b in enumerate(ref):
            s = size["small" if b["box"][2] * b["box"][3] < SMALL else "other"]
            s[0] += i in found; s[1] += 1
        if missed or keep:
            fails.append({"image": n, "missed": [ref[i] for i in missed], "extra": [test[j] for j in keep]})
    return t, size, fails


if __name__ == "__main__":
    ratio = lambda a, b: round(a / b, 3) if b else None
    gt, pred, names = read_json("data/gt.json"), read_json("data/pred.json"), read_json("splits.json")["dev"]
    t, size, fails = evaluate(names, gt, pred)
    fails.sort(key=lambda f: -len(f["missed"]) - len(f["extra"]))
    out = {"label": "person", "confidence": CONF, "iou": IOU, "small_area_px": SMALL, "images": len(names),
           "crowd_policy": "crowd boxes are not counted; predictions mostly inside them are ignored",
           **t, "precision": ratio(t["tp"], t["tp"] + t["fp"]), "recall": ratio(t["tp"], t["tp"] + t["fn"]),
           "recall_by_size": {k: {"found": a, "total": b, "recall": ratio(a, b)} for k, (a, b) in size.items()},
           "failures": fails}
    write_json("baseline.json", out)
    shutil.rmtree("failures", ignore_errors=True)
    for f in fails[:10]:
        draw(f["image"], [(persons(gt[f["image"]]), "lime"), (f["missed"], "red"), (f["extra"], "orange")],
             f"failures/{f['image']}")
    print({k: out[k] for k in ("tp", "fp", "fn", "precision", "recall", "recall_by_size")})
    print("failures/: green = reference, red = missed, orange = extra")
