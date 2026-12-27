"""Day 10. Cut frames from the clips and give every frame its clip as group_id.
python pipeline/frames.py 1.0        -> one frame per second into data/sampled/, and frames.csv
"""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import write_csv


def times(total, fps, every):
    step = max(1, round(fps * every))
    return list(range(0, total, step))


if __name__ == "__main__":
    import cv2
    every, rows = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0, []
    out = Path("data/sampled")
    out.mkdir(parents=True, exist_ok=True)
    clips = sorted(p for p in Path("data/clips").glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov"))
    if not clips:
        raise SystemExit("run day 3 first: python roadmap/d03_clips.py")
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want, i = set(times(total, fps, every)), 0
        while True:  # read in order: seeking is not frame-exact in every codec
            ok, frame = cap.read()
            if not ok:
                break
            if i in want:
                name = f"{clip.stem}_f{i:06d}.jpg"  # the clip is in the name, so two clips never collide
                cv2.imwrite(str(out / name), frame)
                rows.append({"image": name, "group_id": clip.stem, "frame": i, "second": round(i / fps, 2)})
            i += 1
        print(f"{clip.name}: {i} frames at {fps:.1f} fps -> {sum(r['group_id'] == clip.stem for r in rows)} kept")
    write_csv("frames.csv", rows, ["image", "group_id", "frame", "second"])
