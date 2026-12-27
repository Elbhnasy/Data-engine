"""python check.py 3   -> is day 3 finished?        python check.py   -> all days"""
import subprocess
import sys
from pathlib import Path

from pipeline.lib import read_coco, read_csv, read_json

DAYS = {}


def day(n):
    return lambda f: DAYS.setdefault(n, f)


def need(ok, message):
    if not ok:
        raise AssertionError(message)


def filled(path):
    left = Path(path).read_text(encoding="utf-8").count("____")
    need(left == 0, f"{path}: {left} blanks (____) still empty")


def full_rows(path, columns, at_least):
    rows = read_csv(path)
    need(len(rows) >= at_least, f"{path}: {len(rows)} rows, need {at_least}")
    for i, r in enumerate(rows, 2):
        for c in columns:
            need((r[c] or "").strip(), f"{path} line {i}: '{c}' is empty")
    return rows


def pytest(file):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", file], check=False, capture_output=True, text=True)
    need(r.returncode == 0, f"{file} fails. Run: pytest {file}")


@day(1)
def _():
    ok = {"ok", "model_error", "label_suspect", "needs_decision"}
    for r in full_rows("records/audit.csv", ["decision", "reason"], 10):
        need(r["decision"].strip() in ok, f"records/audit.csv: '{r['decision']}' is not one of {sorted(ok)}")


@day(2)
def _():
    rows = read_csv("records/manifest.csv")
    need(len(rows) == len({r["source_id"] for r in rows}) == 200, "records/manifest.csv must have 200 different ids")
    need(Path("lab/run1.csv").read_bytes() == Path("lab/run2.csv").read_bytes(), "run1 and run2 are different")
    need(sum(r["status"] == "rejected" for r in read_csv("lab/run1.csv")) == 2, "the bad batch must have 2 rejected files")


@day(3)
def _():
    s = read_json("splits.json")
    g = s["group_id"]
    need(not {g[n] for n in s["dev"]} & {g[n] for n in s["holdout"]}, "dev and holdout share a group")
    need(len(list(Path("data/frames").glob("*/*.jpg"))) >= 10, "run roadmap/d03_clips.py")


@day(4)
def _():
    b = read_json("baseline.json")
    need(b["images"] == len(read_json("splits.json")["dev"]), "baseline.json is older than splits.json")
    need(b["tp"] + b["fn"] > 0, "no people were counted")


@day(5)
def _():
    need(sum(len(v) for v in read_json("batches.json").values()) == 50, "batches.json must have 50 images")
    filled("docs/guidelines-v1.md")


@day(6)
def _():
    need(len(read_coco("exports/work_a.zip")) == 10, "exports/work_a.zip must have 10 images")
    rows = full_rows("records/review-log.csv", ["image", "error_type", "rule", "status"], 10)
    for r in rows:
        need(r["error_type"] in {"ok", "missing", "extra", "localization"}, f"unknown error_type {r['error_type']}")
        need(r["status"] in {"open", "closed"}, f"unknown status {r['status']}")
    need(any(r["error_type"] != "ok" and r["status"] == "closed" for r in rows), "close at least one issue")


@day(7)
def _():
    from roadmap.d07_qa import compare
    found = compare(read_coco("exports/golden.zip"), read_coco("lab/golden_broken.json"))["errors"]
    need({k: n for n, k in found} == read_json("lab/planted.json"), "the planted errors were not all found")
    need(len(read_coco("exports/work_a_again.zip")) == 5, "exports/work_a_again.zip must have 5 images")
    filled("reports/qa-report.md")


@day(8)
def _():
    t, r = read_json("roundtrip.json")["work_b"], read_json("reviewed.json")
    need({v["image"] for v in r.values() if v["batch"] == "work_b"} == set(t["files"]), "not all images came back")
    need(t["change"]["added"] >= 1 and t["change"]["removed_or_moved"] >= 1, "move one box and add one box in CVAT, then pull")


@day(9)
def _():
    pytest("tests/test_formats.py")
    need(len(list(Path("lab/formats").glob("*.jpg"))) == 10, "run: python pipeline/formats.py")


@day(10)
def _():
    from roadmap.d10_track_qa import load
    need(len(load("exports/track.zip")) >= 3, "track at least 3 objects")
    for r in read_csv("track-qa.csv"):
        need(r["decision"], f"track-qa.csv: track {r['track_id']} frame {r['frame']} has no decision")


@day(11)
def _():
    need(any(b["polygon"] for v in read_coco("exports/shapes.zip").values() for b in v), "no polygons in exports/shapes.zip")
    full_rows("records/label-types.csv", ["image", "shape", "seconds", "good_for"], 10)


@day(12)
def _():
    rows = full_rows("records/label-cost.csv", ["image", "method", "seconds", "accepted", "errors_left"], 20)
    for m in ("manual", "auto"):
        need(sum(r["method"] == m for r in rows) == 10, f"records/label-cost.csv needs 10 rows with method = {m}")


@day(13)
def _():
    full_rows("selection.csv", ["confirmed_errors", "seconds"], 15)


@day(14)
def _():
    from pipeline.release import verify
    tags = subprocess.run(["git", "tag"], check=False, capture_output=True, text=True).stdout.split()
    need({"v1", "v2"} <= set(tags), "git tags v1 and v2 are needed")
    need(verify(), "release/ does not match its manifest")


@day(15)
def _():
    pytest("tests/test_gate.py")
    need(Path("dvc.lock").exists() and Path("build/report.json").exists(), "run: dvc repro")
    need(read_json("build/valid.json") == read_json("inputs/labels.json"), "the build is old or the planted problem is still there")


@day(16)
def _():
    from roadmap.d16_report import tables
    text = Path("reports/batch-report.md").read_text(encoding="utf-8")
    for t in tables(Path("reports/report.sql").read_text(encoding="utf-8")):
        need(t in text, "numbers changed. Run: python roadmap/d16_report.py")
    filled("reports/batch-report.md")


@day(17)
def _():
    for r in full_rows("holdout-review.csv", ["cause"], 10):
        need(r["cause"] in {"ok", "model", "label", "policy"}, f"unknown cause {r['cause']}")
    filled("reports/failure-review.md")


@day(18)
def _():
    from roadmap.d18_delivery import open_db
    n, u = open_db().execute("SELECT count(*), count(DISTINCT batch || source_id) FROM record").fetchone()
    need(n and n == u, "send the batch first")
    filled("reports/incident.md")


@day(19)
def _():
    from roadmap.d19_totals import totals
    print("     ", totals())
    need(len(list(Path("samples").glob("*.jpg"))) == 3, "run: python roadmap/d19_totals.py")
    filled("README.md")


if __name__ == "__main__":
    wanted = [int(a) for a in sys.argv[1:]] or sorted(DAYS)
    for n in wanted:
        try:
            DAYS[n]()
            print(f"day {n:2}: DONE")
        except FileNotFoundError as e:
            print(f"day {n:2}: missing file {e.filename}")
        except (AssertionError, SystemExit, KeyError, ValueError) as e:
            print(f"day {n:2}: not yet. {e}")
