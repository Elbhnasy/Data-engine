"""Day 19. Where did every image end up? The numbers must add up to the original count."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import draw, persons, read_csv, read_json, rng


def totals():
    manifest, splits = read_csv("records/manifest.csv"), read_json("splits.json")
    out_ids = {r["source_id"] for r in manifest if r["status"] == "rejected"} | {Path(n).stem for n in splits["excluded"]}
    touched = {Path(n).stem for b in read_json("batches.json").values() for n in b}
    log = read_csv("records/review-log.csv")
    pending = {Path(r["image"]).stem for r in log if r["status"] == "open"}
    count = {"excluded": 0, "in_review": 0, "accepted": 0, "not_labeled_yet": 0}
    for r in manifest:
        i = r["source_id"]
        count["excluded" if i in out_ids else "in_review" if i in pending
              else "accepted" if i in touched else "not_labeled_yet"] += 1
    assert sum(count.values()) == len(manifest)
    return {"total": len(manifest), **count}


if __name__ == "__main__":
    t = totals()
    print("| " + " | ".join(t) + " |\n|" + " --- |" * len(t) + "\n| " + " | ".join(map(str, t.values())) + " |")
    done = read_json("reviewed.json")
    for sid in rng().sample(sorted(done), min(3, len(done))):
        draw(done[sid]["image"], [(persons(done[sid]["reviewed"]), "lime")], f"samples/{done[sid]['image']}")
    print("samples/: 3 random reviewed images")
