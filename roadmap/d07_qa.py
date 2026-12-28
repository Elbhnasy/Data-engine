"""Day 7.
python roadmap/d07_qa.py plant   exports/golden.zip             -> lab/golden_broken.json with 3 known errors
python roadmap/d07_qa.py compare exports/golden.zip OTHER       -> precision, recall, list of errors
"""
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import LAB, iou, match, persons, read_coco, write_coco, write_json


def plant(ref):
    broken: dict[str, list[dict[str, Any]]] = {n: [dict(b, box=list(b["box"])) for b in persons(v)] for n, v in ref.items()}
    names = [n for n in sorted(broken) if broken[n]]
    if len(names) < 3:
        raise SystemExit("need at least 3 images with people")
    a, b, c = names[:3]
    broken[a].pop(0)                                             # missing
    x, y, w, h = broken[b][0]["box"]
    broken[b].append({"label": "person", "box": [0.0, 0.0, max(w / 4, 4), max(h / 4, 4)]})  # extra
    x, y, w, h = broken[c][0]["box"]
    broken[c][0]["box"] = [x + w * 0.6, y, w, h]                 # localization
    return broken, {"missing": a, "extra": b, "localization": c}


def compare(ref, test, threshold=0.5):
    if set(ref) != set(test):
        only = sorted(set(ref) ^ set(test))
        print("note: images not in both files are skipped:", len(only))
    tp = fp = fn = 0
    errors = []
    for n in sorted(set(ref) & set(test)):
        r, t = persons(ref[n]), persons(test[n])
        pairs, missed, extra = match(r, t, threshold)
        tp, fn, fp = tp + len(pairs), fn + len(missed), fp + len(extra)
        for i in missed:
            j = max(extra, key=lambda j: iou(r[i]["box"], t[j]["box"]), default=None)
            if j is not None and iou(r[i]["box"], t[j]["box"]) >= 0.1:
                extra.remove(j)
                errors.append((n, "localization"))
            else:
                errors.append((n, "missing"))
        errors += [(n, "extra")] * len(extra)
    return {"images": len(set(ref) & set(test)), "defective_images": len({n for n, _ in errors}),
            "tp": tp, "fp": fp, "fn": fn, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None, "errors": errors}


if __name__ == "__main__":
    if sys.argv[1] == "plant":
        broken, where = plant(read_coco(sys.argv[2]))
        write_json(LAB / "planted.json", where)
        LAB.mkdir(exist_ok=True)
        write_coco(LAB / "golden_broken.json", broken)
        print("lab/golden_broken.json written. The answers are in lab/planted.json")
    else:
        r = compare(read_coco(sys.argv[2]), read_coco(sys.argv[3]))
        errors = r.pop("errors")
        print(r)
        for n, kind in errors:
            print("  ", kind.ljust(13), n)
