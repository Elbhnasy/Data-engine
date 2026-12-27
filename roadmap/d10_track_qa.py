"""Day 10. Read a CVAT 'MOT 1.1' export and list broken tracks and sudden jumps.
python roadmap/d10_track_qa.py exports/track.zip
"""
import csv
import io
import sys
import zipfile
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import iou, write_csv


def load(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("gt.txt"))
        text = z.read(name).decode()
    tracks = defaultdict(dict)
    for r in csv.reader(io.StringIO(text)):
        if r:
            tracks[int(r[1])][int(r[0])] = [float(v) for v in r[2:6]]
    return tracks


def find(tracks, min_iou=0.3):
    rows = []
    for tid, boxes in sorted(tracks.items()):
        frames = sorted(boxes)
        for a, b in pairwise(frames):
            if b - a > 1:
                rows.append({"track_id": tid, "frame": b, "problem": "gap", "detail": f"missing {b - a - 1} frames"})
            elif iou(boxes[a], boxes[b]) < min_iou:
                rows.append({"track_id": tid, "frame": b, "problem": "jump",
                             "detail": f"overlap with last frame {iou(boxes[a], boxes[b]):.2f}"})
    return rows


if __name__ == "__main__":
    tracks = load(sys.argv[1])
    rows = find(tracks)
    write_csv("track-qa.csv", [dict(r, decision="") for r in rows], ["track_id", "frame", "problem", "detail", "decision"])
    for tid, b in sorted(tracks.items()):
        print(f"track {tid}: frames {min(b)}-{max(b)}, {len(b)} boxes")
    print(f"track-qa.csv: {len(rows)} things to look at")
