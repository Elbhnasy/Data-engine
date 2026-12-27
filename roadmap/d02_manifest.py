"""Day 2. Usage: python roadmap/d02_manifest.py [folder] [output.csv]   |   python roadmap/d02_manifest.py --make-bad"""
import hashlib
import shutil
import sys
from pathlib import Path

from PIL import Image

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, LAB, read_json, write_csv

FIELDS = ["source_id", "path", "sha256", "width", "height", "split", "status", "reason"]


def build(folder):
    split = read_json("data/split.json")
    where = {n: k for k, names in split.items() for n in names}
    seen, rows = {}, []
    for p in sorted(Path(folder).iterdir()):
        if not p.is_file():
            continue
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        row = {"source_id": p.stem, "path": p.as_posix(), "sha256": sha, "width": "", "height": "",
               "split": where.get(p.name, ""), "status": "accepted", "reason": ""}
        try:
            with Image.open(p) as im:
                im.load()
                row["width"], row["height"] = im.size
        except (OSError, EOFError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
            row.update(status="rejected", reason=f"corrupt: {type(e).__name__}")
        if row["status"] == "accepted" and sha in seen:
            row.update(status="rejected", reason=f"duplicate of {seen[sha]}")
        seen.setdefault(sha, p.stem)
        rows.append(row)
    return rows


def make_bad(out=LAB / "bad_batch"):
    out.mkdir(parents=True, exist_ok=True)
    good = sorted(IMAGES.iterdir())[:5]
    for p in good:
        shutil.copy(p, out / p.name)
    shutil.copy(good[0], out / "zz_copy.jpg")                      # same bytes, new name
    (out / "zz_broken.jpg").write_bytes(good[1].read_bytes()[:900])  # cut in the middle
    print("made", out)


if __name__ == "__main__":
    if "--make-bad" in sys.argv:
        make_bad()
    else:
        folder = sys.argv[1] if len(sys.argv) > 1 else IMAGES
        out = sys.argv[2] if len(sys.argv) > 2 else "records/manifest.csv"
        rows = build(folder)
        write_csv(out, rows, FIELDS)
        bad = [r for r in rows if r["status"] == "rejected"]
        print(f"{out}: {len(rows)} records, {len(bad)} rejected")
        for r in bad:
            print("  ", r["path"], "->", r["reason"])
