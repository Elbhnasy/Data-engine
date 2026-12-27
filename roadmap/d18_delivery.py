"""Day 18. A tiny delivery store, to break on purpose.
python roadmap/d18_delivery.py send [--fail-after 5]     python roadmap/d18_delivery.py swap     python roadmap/d18_delivery.py status
"""
import sqlite3
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import LAB, read_json

LAB.mkdir(exist_ok=True)
DB = LAB / "store.db"


def open_db():
    db = sqlite3.connect(DB)
    db.execute("CREATE TABLE IF NOT EXISTS record (batch TEXT, source_id TEXT, sha TEXT, PRIMARY KEY (batch, source_id))")
    return db


def send(classes, fail_after=None):
    data, want = read_json("release/labels.json"), read_json("config/classes.json")
    if classes != want:
        raise SystemExit(f"STOPPED: class order is {classes}, expected {want}. Nothing was sent.")
    batch, db, new = read_json("release/release-manifest.json")["version"], open_db(), 0
    for i, r in enumerate(data["records"]):
        if i == fail_after:
            raise SystemExit(f"CONNECTION LOST after {i} records. Run send again.")
        new += db.execute("INSERT OR IGNORE INTO record VALUES (?,?,?)", (batch, r["source_id"], r["sha256"])).rowcount
        db.commit()
    print(f"sent {batch}: {new} new, {len(data['records']) - new} already there")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "send":
        send(read_json("release/labels.json")["classes"], int(sys.argv[3]) if "--fail-after" in sys.argv else None)
    elif cmd == "swap":
        send(["car", "person"])
    else:
        for batch, n, u in open_db().execute("SELECT batch, count(*), count(DISTINCT source_id) FROM record GROUP BY batch"):
            print(f"{batch}: {n} records, {n - u} duplicates")
