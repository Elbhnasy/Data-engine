"""Day 2 and day 15. Check a YOLO dataset folder the way a careful colleague would, before anyone trains on it.
python pipeline/validate_ds.py --make-bad            -> lab/bad_dataset with one of every fault
python pipeline/validate_ds.py lab/bad_dataset       -> validation-report.csv, exit code 1 when something is wrong
Expected layout: data.yaml, <split>/images/*.jpg, <split>/labels/*.txt, and optionally expected.csv
(image, split, sha256, group_id): what was supposed to arrive.
"""
import hashlib
import shutil
import sys
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, LAB, persons, read_csv, read_json, write_csv

FIX = {
    "corrupt_image": "ask for the file again; never repair it by hand",
    "duplicate_file": "keep one, and write down which one you dropped",
    "duplicate_name": "rename to batch__name, and join by source_id instead of file name",
    "missing_label": "no file means nobody looked. An empty file means nobody is there",
    "orphan_label": "find its image before you delete anything",
    "class_id": "fix the class map in one place, then export again",
    "class_names": "map by name; never renumber by hand",
    "bad_row": "re-export; a hand edit hides the cause",
    "pixel_coordinates": "this was never YOLO: divide by the image size in the converter",
    "empty_box": "send it back to the annotator",
    "outside_image": "clip if under a pixel, otherwise check for a wrong image size",
    "duplicate_box": "remove the copy, and check whether two sources were merged",
    "leakage": "move the whole group to one side, then rebuild the version",
    "wrong_split": "rebuild from rf-splits.json; do not move files by hand",
    "changed_file": "the bytes differ from the manifest: wrong version or a re-encoded copy",
    "missing_image": "partial upload or download: run the transfer again, then compare counts",
    "unexpected_image": "find out which batch it came from",
}


def yolo_rows(text):
    """Yield (line_number, problem, detail) for every bad row in one label file."""
    seen = set()
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            c, nums = float(parts[0]), [float(v) for v in parts[1:]]
        except ValueError:
            yield i, "bad_row", line[:60], None
            continue
        if len(nums) != 4 or c != int(c) or c < 0:
            yield i, "bad_row", f"expected 'class cx cy w h', got {line[:60]!r}", None
            continue
        cx, cy, w, h = nums
        if line in seen:
            yield i, "duplicate_box", line[:60], None
        seen.add(line)
        if max(nums) > 2:  # clearly not a ratio
            yield i, "pixel_coordinates", line[:60], None
        elif w <= 0 or h <= 0:
            yield i, "empty_box", line[:60], None
        elif cx - w / 2 < -0.005 or cy - h / 2 < -0.005 or cx + w / 2 > 1.005 or cy + h / 2 > 1.005:
            yield i, "outside_image", line[:60], None
        yield i, None, "", int(c)


def validate(root, classes):
    import yaml
    from PIL import Image
    # Pillow has no common base error: a damaged file can raise any of these, depending on its format
    unreadable = (OSError, ValueError, SyntaxError, TypeError, ArithmeticError, LookupError, EOFError, Image.DecompressionBombError)
    root, out = Path(root), []
    say = lambda check, file, detail: out.append({"check": check, "file": str(file), "detail": detail, "fix": FIX[check]})
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    if names != classes:
        say("class_names", "data.yaml", f"{names}, expected {classes}")
    by_hash, by_name, found = defaultdict(list), defaultdict(set), {}
    for p in sorted(root.glob("*/images/*")):
        split, sha = p.parts[-3], hashlib.sha256(p.read_bytes()).hexdigest()
        by_hash[sha].append(p.relative_to(root).as_posix())
        by_name[p.name].add(sha)
        found[p.name] = (split, sha)
        try:
            with Image.open(p) as im:
                im.load()
        except unreadable as e:
            say("corrupt_image", p.relative_to(root), type(e).__name__)
        label = root / split / "labels" / (p.stem + ".txt")
        if not label.exists():
            say("missing_label", p.relative_to(root), "no label file")
            continue
        for line, check, detail, c in yolo_rows(label.read_text(encoding="utf-8")):
            if check:
                say(check, label.relative_to(root), f"line {line}: {detail}")
            elif c is not None and c >= len(names):
                say("class_id", label.relative_to(root), f"line {line}: class {c}, only {len(names)} classes")
    for paths in by_hash.values():
        if len(paths) > 1:
            say("duplicate_file", paths[1], f"same bytes as {paths[0]}")
    for n, shas in by_name.items():
        if len(shas) > 1:
            say("duplicate_name", n, f"{len(shas)} different images share this name")
    for p in sorted(root.glob("*/labels/*.txt")):
        if not any((root / p.parts[-3] / "images").glob(p.stem + ".*")):
            say("orphan_label", p.relative_to(root), "no image with this name")
    if (root / "expected.csv").exists():
        check_expected(read_csv(root / "expected.csv"), found, say)
    return out


def check_expected(expected, found, say):
    where = defaultdict(set)
    for r in expected:
        if r["image"] not in found:
            say("missing_image", r["image"], "listed in expected.csv, not in the folder")
            continue
        split, sha = found[r["image"]]
        where[r["group_id"]].add(split)
        if split != r["split"]:
            say("wrong_split", r["image"], f"in {split}, expected {r['split']}")
        if sha != r["sha256"]:
            say("changed_file", r["image"], "sha256 differs from the manifest")
    for g, s in where.items():
        if len(s) > 1:
            say("leakage", g, f"group is in {sorted(s)}")
    for n in sorted(set(found) - {r["image"] for r in expected}):
        say("unexpected_image", n, "not in expected.csv")


def make_bad(root=LAB / "bad_dataset"):
    """A small clean dataset first, then one fault at a time. The answers go to lab/bad_dataset_answers.json."""
    from PIL import Image

    from pipeline.formats import to_lines
    shutil.rmtree(root, ignore_errors=True)
    gt, held = read_json("data/gt.json"), set(read_json("data/split.json")["holdout"])
    names = [n for n in sorted(gt) if n not in held and len(persons(gt[n])) >= 2][:16]
    expected, label = [], {}
    for i, n in enumerate(names):
        split = "valid" if i >= 12 else "train"
        for sub in ("images", "labels"):
            (root / split / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy(IMAGES / n, root / split / "images" / n)
        with Image.open(IMAGES / n) as im:
            size = im.size
        label[n] = root / split / "labels" / (Path(n).stem + ".txt")
        label[n].write_text("\n".join(to_lines(persons(gt[n]), ["person"], *size)))
        expected.append({"image": n, "split": split, "sha256": hashlib.sha256((IMAGES / n).read_bytes()).hexdigest(), "group_id": f"g{i}"})
    (root / "data.yaml").write_text("train: train/images\nval: valid/images\nnames: {0: person}\n")
    clean = validate(root, ["person"])
    first = lambda n: label[n].read_text().splitlines()
    image = lambda n: label[n].parent.parent / "images" / n
    edit = lambda n, row: label[n].write_text("\n".join([row] + first(n)[1:]))
    shutil.copy(image(names[1]), image(names[1]).with_name("zz_copy.jpg"))
    shutil.copy(label[names[1]], label[names[1]].with_name("zz_copy.txt"))
    data = image(names[0]).read_bytes()
    image(names[0]).write_bytes(data[: len(data) // 3])
    label[names[2]].unlink()
    edit(names[3], "7 0.5 0.5 0.1 0.1")
    edit(names[4], "0 320 240 100 80")
    edit(names[5], "0 0.5 0.5 0 0.1")
    edit(names[6], "0 0.98 0.5 0.3 0.1")
    label[names[7]].write_text("\n".join(first(names[7]) + first(names[7])[:1]))
    edit(names[8], "0 0.5 0.5 0.1")
    (root / "train" / "labels" / "ghost.txt").write_text("0 0.5 0.5 0.1 0.1")
    image(names[9]).unlink()
    label[names[9]].unlink()
    expected[13]["group_id"] = expected[10]["group_id"]
    expected[14]["split"] = "train"
    shutil.copy(IMAGES / names[1], root / "valid" / "images" / names[11])   # same name, another picture
    (root / "valid" / "labels" / (Path(names[11]).stem + ".txt")).write_text("")
    (root / "data.yaml").write_text("train: train/images\nval: valid/images\nnames: {0: pedestrian}\n")
    write_csv(root / "expected.csv", expected, ["image", "split", "sha256", "group_id"])
    print(f"{root}: was clean ({len(clean)} problems), now has every fault planted")


if __name__ == "__main__":
    if "--make-bad" in sys.argv:
        make_bad()
        raise SystemExit
    rows = validate(sys.argv[1], read_json("config/classes.json"))
    write_csv("validation-report.csv", rows, ["check", "file", "detail", "fix"])
    for r in rows:
        print(f"{r['check'].ljust(18)} {r['file'].ljust(34)} {r['detail']}")
    print(f"validation-report.csv: {len(rows)} problems, {len({r['check'] for r in rows})} kinds")
    sys.exit(bool(rows))
