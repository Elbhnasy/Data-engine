"""Day 15. The steps that dvc.yaml runs. Each one stops the build with a clear message.
python pipeline/gate.py validate | split | export | report        python pipeline/gate.py break leak | class     python pipeline/gate.py fix
"""
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.formats import check_box, to_lines
from pipeline.lib import read_csv, read_json, write_json

SRC, OUT = Path("inputs/labels.json"), Path("build")


def stop(errors):
    if errors:
        raise SystemExit("GATE FAILED\n  " + "\n  ".join(errors[:10]))


def sizes():
    return {r["source_id"]: (int(r["width"]), int(r["height"])) for r in read_csv("records/manifest.csv") if r["status"] == "accepted"}


def find_errors(data, size, classes):
    errors = [] if data["classes"] == classes else [f"class order is {data['classes']}, expected {classes}"]
    seen = Counter(r["source_id"] for r in data["records"])
    errors += [f"{k}: appears {v} times" for k, v in seen.items() if v > 1]
    for r in data["records"]:
        if r["source_id"] not in size:
            errors.append(f"{r['source_id']}: not in manifest")
            continue
        for b in r["boxes"]:
            if b["label"] not in classes:
                errors.append(f"{r['source_id']}: unknown class {b['label']!r}")
            try:
                check_box(b["box"], *size[r["source_id"]])
            except ValueError as e:
                errors.append(f"{r['source_id']}: {e}")
    return errors


def find_leaks(data, splits):
    held = {splits["group_id"][n] for n in splits["holdout"]}
    return [f"{r['source_id']}: group {r['group_id']} is reserved for holdout"
            for r in data["records"] if r["group_id"] in held and r["split"] != "holdout"]


def validate():
    data = read_json(SRC)
    stop(find_errors(data, sizes(), read_json("config/classes.json")))
    write_json(OUT / "valid.json", data)


def split():
    data = read_json(OUT / "valid.json")
    stop(find_leaks(data, read_json("splits.json")))
    write_json(OUT / "checked.json", data)


def export():
    data, size = read_json(OUT / "checked.json"), sizes()
    folder = OUT / "yolo"
    folder.mkdir(parents=True, exist_ok=True)
    for r in data["records"]:
        lines = to_lines(r["boxes"], data["classes"], *size[r["source_id"]])
        (folder / f"{r['source_id']}.txt").write_text("\n".join(lines))
    (folder / "classes.txt").write_text("\n".join(data["classes"]))


def report():
    data = read_json(OUT / "checked.json")
    write_json(OUT / "report.json", {"images": len(data["records"]), "boxes": sum(len(r["boxes"]) for r in data["records"]),
                                     "yolo_files": len(list((OUT / "yolo").glob("*.txt"))) - 1})


def fix():
    SRC.parent.mkdir(exist_ok=True)
    SRC.write_text(Path("release/labels.json").read_text())
    print("inputs/labels.json copied from release/")


def break_it(kind):
    data = read_json(SRC)
    if kind == "class":
        data["records"][0]["boxes"].append({"label": "persn", "box": [1, 1, 20, 20]})
    else:
        splits = read_json("splits.json")
        data["records"][0]["group_id"] = splits["group_id"][splits["holdout"][0]]
    write_json(SRC, data)
    print("inputs/labels.json now has a planted problem:", kind)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "break":
        break_it(sys.argv[2])
    else:
        {"validate": validate, "split": split, "export": export, "report": report, "fix": fix}[step]()
