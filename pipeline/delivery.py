"""Day 19. A delivery folder another person can check without asking you anything.
python pipeline/delivery.py build exports/yolo_reviewed     -> exports/delivery/
python pipeline/delivery.py verify exports/delivery         on their machine
"""
import hashlib
import shutil
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import coco_dict, load
from pipeline.lib import read_json, write_json
from pipeline.validate_ds import validate

SUMS = "SHA256SUMS"


def sums(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != SUMS and p.suffix != ".cache"}


def verify(root):
    want = {}
    for line in (root / SUMS).read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        want[name] = digest
    got = sums(root)
    return [f"missing: {n}" for n in want if n not in got] + [f"changed: {n}" for n in want if n in got and got[n] != want[n]] \
        + [f"not listed: {n}" for n in got if n not in want]


def build(source, out=Path("exports/delivery")):
    faults = validate(source, read_json("config/classes.json"))
    if faults:
        raise SystemExit(f"STOPPED: {len(faults)} problems. Run: python pipeline/validate_ds.py {source}")
    card = Path("docs/dataset-card.md").read_text(encoding="utf-8")
    if "____" in card:
        raise SystemExit("STOPPED: docs/dataset-card.md still has blanks (____)")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(source, out / "yolo", ignore=shutil.ignore_patterns("*.cache"))
    ds = load(source)
    count = {}
    for split in ("train", "valid"):
        part = {"classes": ds["classes"], "images": {n: r for n, r in ds["images"].items() if r["split"] == split}}
        write_json(out / "coco" / f"{split}.json", coco_dict(part))
        count[split] = [len(part["images"]), sum(len(r["boxes"]) for r in part["images"].values())]
    table = "| split | images | boxes |\n| --- | --- | --- |\n" + "\n".join(f"| {k} | {a} | {b} |" for k, (a, b) in count.items())
    (out / "README.md").write_text(card.replace("<!-- counts -->", table), encoding="utf-8")
    for f in ("config/classes.json", "docs/guidelines-v1.md", "rf-splits.json"):
        shutil.copy(f, out / Path(f).name)
    (out / SUMS).write_text("".join(f"{h}  {n}\n" for n, h in sums(out).items()), encoding="utf-8")
    print(f"{out}: {count}, {len(sums(out))} files")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        bad = verify(Path(sys.argv[2]))
        print("\n".join(bad) or "OK: every file matches SHA256SUMS")
        sys.exit(bool(bad))
