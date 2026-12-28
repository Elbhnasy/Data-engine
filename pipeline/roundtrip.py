"""Day 9. Did the labels survive the trip? Works on any two exports pipeline/adapters.py can read.
python pipeline/roundtrip.py compare BEFORE AFTER [--map config/class-map.json] [--fit stretch|letterbox] [--out report.json]
python pipeline/roundtrip.py break SOURCE OUT.json drop|swap|rename|shift|yolo     plant one known fault
python pipeline/roundtrip.py to-cvat SOURCE OUT.zip       python pipeline/roundtrip.py to-coco SOURCE OUT.json
python pipeline/roundtrip.py reference work_a OUT.json    our own labels for one batch, the ones roboflow_tools/rf_push.py sends
Add --only work_a to look at one batch inside a bigger export.
"""
import argparse
import copy
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import coco_dict, load, manifest_sizes, write_cvat_yolo
from pipeline.lib import match, persons, read_json, write_json


def undo_resize(box, size, original, fit):
    """Move a box from the exported image size back to the original image size."""
    (w, h), (W, H) = size, original
    x, y, bw, bh = box
    if fit == "letterbox":  # Roboflow 'Fit (black edges) in': one scale, equal bars
        s = min(w / W, h / H)
        px, py = (w - W * s) / 2, (h - H * s) / 2
        return [(x - px) / s, (y - py) / s, bw / s, bh / s]
    return [x * W / w, y * H / h, bw * W / w, bh * H / h]


def compare(before, after, class_map=None, fit="stretch", tolerance=1.0):
    names = class_map or {}
    a, b = before["images"], after["images"]
    out = {"images_before": len(a), "images_after": len(b), "missing_images": sorted(set(a) - set(b)),
           "extra_images": sorted(set(b) - set(a)), "lost": [], "added": [], "relabeled": [], "moved": [],
           "boxes_before": sum(len(r["boxes"]) for r in a.values()), "boxes_after": sum(len(r["boxes"]) for r in b.values()),
           "biggest_shift_px": 0.0}
    seen = {names.get(c, c) for c in before["classes"]}
    out["unknown_classes"] = sorted({x["label"] for r in b.values() for x in r["boxes"]} - seen)
    for n in sorted(set(a) & set(b)):
        original, size = (a[n]["width"], a[n]["height"]), (b[n]["width"], b[n]["height"])
        old = [{"label": names.get(x["label"], x["label"]), "box": x["box"]} for x in a[n]["boxes"]]
        new = [{"label": x["label"], "box": undo_resize(x["box"], size, original, fit)} for x in b[n]["boxes"]]
        one = lambda boxes: [{"label": "any", "box": x["box"]} for x in boxes]  # position first, class second
        pairs, lost, added = match(one(old), one(new), 0.5)
        out["lost"] += [f"{n}: {old[i]['label']} {[round(v, 1) for v in old[i]['box']]}" for i in lost]
        out["added"] += [f"{n}: {new[j]['label']} {[round(v, 1) for v in new[j]['box']]}" for j in added]
        for i, j in pairs:
            shift = max(abs(p - q) for p, q in zip(old[i]["box"], new[j]["box"]))
            out["biggest_shift_px"] = round(max(out["biggest_shift_px"], shift), 3)
            if old[i]["label"] != new[j]["label"]:
                out["relabeled"].append(f"{n}: {old[i]['label']} -> {new[j]['label']}")
            if shift > tolerance:
                out["moved"].append(f"{n}: {shift:.1f} px")
    out["ok"] = not any(out[k] for k in ("missing_images", "extra_images", "lost", "added", "relabeled", "moved", "unknown_classes"))
    return out


def plant(ds, kind):
    ds = copy.deepcopy(ds)
    name = next(n for n, r in sorted(ds["images"].items()) if r["boxes"])
    r = ds["images"][name]
    if kind == "drop":
        r["boxes"].pop()
    elif kind == "swap":
        ds["classes"] = ds["classes"] + ["car"]
        r["boxes"][0]["label"] = "car"
    elif kind == "rename":
        ds["images"]["copy_" + name] = ds["images"].pop(name)
    elif kind == "shift":
        r["boxes"][0]["box"][0] += 5
    else:  # someone read a YOLO centre as a corner
        for b in r["boxes"]:
            x, y, w, h = b["box"]
            b["box"] = [x + w / 2, y + h / 2, w, h]
    return ds, name


def only(ds, batch):
    from roboflow_tools.rf_push import batch_files
    keep = set(batch_files(batch))
    return {"classes": ds["classes"], "images": {n: r for n, r in ds["images"].items() if n in keep}}


def reference(batch):
    gt, sizes = read_json("data/gt.json"), manifest_sizes()
    if sizes is None:
        raise SystemExit("no records/manifest.csv yet. Run: python roadmap/d02_manifest.py")
    from roboflow_tools.rf_push import batch_files
    return {"classes": ["person"], "images": {n: {
        "width": sizes[n][0], "height": sizes[n][1], "split": "", "path": None,
        "boxes": [{"label": "person", "box": b["box"]} for b in persons(gt[n]) if not b.get("crowd")]}
        for n in batch_files(batch)}}


def show(report):
    for k, v in report.items():
        if isinstance(v, list):
            print(f"  {k.ljust(17)} {len(v)}" + "".join(f"\n      {x}" for x in v[:5]))
        elif k != "ok":
            print(f"  {k.ljust(17)} {v}")
    print("ROUND TRIP OK" if report["ok"] else "ROUND TRIP BROKEN")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["compare", "break", "to-cvat", "to-coco", "reference"])
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("kind", nargs="?", default="drop", choices=["drop", "swap", "rename", "shift", "yolo"])
    p.add_argument("--map")
    p.add_argument("--fit", choices=["stretch", "letterbox"], default="stretch")
    p.add_argument("--out", default="roundtrip-report.json")
    p.add_argument("--only")
    o = p.parse_args()
    read = lambda path: only(load(path), o.only) if o.only else load(path)
    if o.command == "compare":
        report = compare(read(o.source), read(o.target), read_json(o.map) if o.map else None, o.fit)
        write_json(o.out, {"before": o.source, "after": o.target, **report})
        show(report)
        sys.exit(not report["ok"])
    ds = reference(o.source) if o.command == "reference" else read(o.source)
    if o.command == "break":
        ds, name = plant(ds, o.kind)
        print(f"planted '{o.kind}' in {name}")
    if o.command == "to-cvat":
        write_cvat_yolo(ds, o.target)
    else:
        write_json(o.target, coco_dict(ds))
    print(Path(o.target), len(ds["images"]), "images", sum(len(r["boxes"]) for r in ds["images"].values()), "boxes", ds["classes"])
