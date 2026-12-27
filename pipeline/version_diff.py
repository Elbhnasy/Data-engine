"""Day 14. What changed between two versions? Works on Roboflow exports, CVAT exports and release/labels.json.
python pipeline/version_diff.py OLD NEW [letterbox]      -> version-diff.json
Compare versions without augmentation. Add letterbox when NEW was resized with Fit (black edges).
"""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import load
from pipeline.lib import write_json
from pipeline.roundtrip import compare


def diff(old, new, fit="stretch"):
    r = compare(old, new, fit=fit)
    a, b = old["images"], new["images"]
    both = set(a) & set(b)
    count = lambda ds: {c: sum(x["label"] == c for i in ds["images"].values() for x in i["boxes"]) for c in ds["classes"]}
    return {"images": [len(a), len(b)], "images_added": r["extra_images"], "images_removed": r["missing_images"],
            "boxes": [r["boxes_before"], r["boxes_after"]], "boxes_added": r["added"], "boxes_removed": r["lost"],
            "boxes_moved": r["moved"], "relabeled": r["relabeled"], "classes": [count(old), count(new)],
            "split_changed": sorted(f"{n}: {a[n]['split']} -> {b[n]['split']}" for n in both
                                    if a[n]["split"] and b[n]["split"] and a[n]["split"] != b[n]["split"])}


if __name__ == "__main__":
    d = diff(load(sys.argv[1]), load(sys.argv[2]), *sys.argv[3:4])
    write_json("version-diff.json", {"old": sys.argv[1], "new": sys.argv[2], **d})
    for k, v in d.items():
        print(k.ljust(16), v if k in ("images", "boxes", "classes") else f"{len(v)} {v[:3]}")
