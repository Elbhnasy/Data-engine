"""Day 8. An annotation platform nobody documented for you. Find out what its export means, then write the adapter.
python annotations/local_platform.py fake work_b            -> lab/local_platform/work_b.csv: a strange export to study
python annotations/local_platform.py probe FILE.csv work_b  -> tries every box format against boxes you already know
python annotations/local_platform.py convert FILE.csv work_b OUT.json  -> normal COCO, ready for pipeline/roundtrip.py compare
"""
import csv
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import coco_dict, manifest_sizes
from pipeline.lib import iou, read_json, write_json
from pipeline.roundtrip import reference

FORMATS = {
    "x1 y1 x2 y2": lambda a, b, c, d: [a, b, c - a, d - b],
    "y1 x1 y2 x2": lambda a, b, c, d: [b, a, d - b, c - a],
    "x y w h": lambda a, b, c, d: [a, b, c, d],
    "cx cy w h": lambda a, b, c, d: [a - c / 2, b - d / 2, c, d],
}
UNITS = {"pixels": lambda box, w, h: box, "ratio 0-1": lambda box, w, h: [box[0] * w, box[1] * h, box[2] * w, box[3] * h],
         "ratio 0-1000": lambda box, w, h: [box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000]}


def rows_of(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(r[0], r[1], [float(v) for v in r[2:6]]) for r in csv.reader(f, delimiter=";") if r and not r[0].startswith("#")]


def probe(rows, known):
    """Score = mean best overlap with boxes you are sure about. Only one format should come close to 1."""
    scores = []
    for f, shape in FORMATS.items():
        for u, scale in UNITS.items():
            got = []
            for name, _, nums in rows:
                if name in known:
                    r = known[name]
                    box = scale(shape(*nums), r["width"], r["height"])
                    ok = box[2] > 0 and box[3] > 0
                    got.append(max((iou(box, b["box"]) for b in r["boxes"]), default=0) if ok else 0)
            scores.append((round(sum(got) / len(got), 3) if got else 0, f, u))
    return sorted(scores, reverse=True)


def convert(rows, names, sizes, fmt, unit, class_map):
    ds = {"classes": sorted(set(class_map.values())), "images": {
        n: {"width": sizes[n][0], "height": sizes[n][1], "split": "", "path": None, "boxes": []} for n in names}}
    for name, tag, nums in rows:
        if name not in ds["images"]:
            raise SystemExit(f"{name}: not one of ours")
        if tag not in class_map:
            raise SystemExit(f"class {tag!r} is not in config/local-class-map.json. Decide what it means; do not guess.")
        r = ds["images"][name]
        r["boxes"].append({"label": class_map[tag], "box": UNITS[unit](FORMATS[fmt](*nums), r["width"], r["height"])})
    return ds


if __name__ == "__main__":
    cmd, batch = sys.argv[1], sys.argv[2] if sys.argv[1] == "fake" else sys.argv[3]
    known = reference(batch)["images"]
    if cmd == "fake":
        out = Path(f"lab/local_platform/{batch}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            f.write("# export v3\n")
            w = csv.writer(f, delimiter=";")
            for n, r in known.items():
                for i, b in enumerate(r["boxes"]):
                    x, y, bw, bh = b["box"]
                    vals = (y / r["height"], x / r["width"], (y + bh) / r["height"], (x + bw) / r["width"])
                    w.writerow([n, "PED" if i % 2 else "Person "] + [f"{v * 1000:.2f}" for v in vals])
        print(out)
    else:
        rows = rows_of(sys.argv[2])
        best = probe(rows, known)
        if cmd == "probe":
            for score, f, u in best[:4]:
                print(f"{score:.3f}  {f.ljust(12)} {u}")
            print("classes seen:", sorted({r[1] for r in rows}))
        else:
            if best[0][0] < 0.9:
                raise SystemExit(f"no format fits well (best {best[0]}). Do not convert.")
            ds = convert(rows, list(known), manifest_sizes(), best[0][1], best[0][2], read_json("config/local-class-map.json"))
            write_json(sys.argv[4], coco_dict(ds))
            print(sys.argv[4], "read as", best[0][1], best[0][2])
