"""Day 5. Choose every image you will label in this project, once, and copy them to batches/."""
import shutil
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, persons, read_csv, read_json, rng, write_json

if Path("batches.json").exists():
    raise SystemExit("batches.json already exists. Delete it only if you want to start over.")
gt, dev = read_json("data/gt.json"), read_json("splits.json")["dev"]
seen = {r["image"] for r in read_csv("records/audit.csv")}
free = [n for n in dev if n not in seen]
people, empty = [n for n in free if 1 <= len(persons(gt[n])) <= 8], [n for n in free if not persons(gt[n])]
rng().shuffle(people)
rng().shuffle(empty)
pool = (people + empty)[:50]  # images without people fill the gap; they test for extra boxes
out = {"golden": pool[:10], "work_a": pool[10:20], "work_b": pool[20:30]}
# manual and auto get the same mix of crowded and empty scenes
rest = sorted(pool[30:50], key=lambda n: len(persons(gt[n])))
out["manual"], out["auto"] = rest[0::4] + rest[3::4], rest[1::4] + rest[2::4]
assert sum(map(len, out.values())) == 50, "not enough images"
for name, files in out.items():
    folder = Path("batches") / name
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy(IMAGES / f, folder / f)
write_json("batches.json", out)
print({k: len(v) for k, v in out.items()}, "-> batches/")
