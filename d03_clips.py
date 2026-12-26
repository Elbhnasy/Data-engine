"""Day 3. Copy 2 short clips from Quickstart Video and cut 5 frames from each."""
import shutil
from pathlib import Path

import cv2


def cut(clip, out, count=5):
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(clip))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for k in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k * (total - 1) // (count - 1))
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(str(out / f"{k}.jpg"), frame)
    print(clip, "->", len(list(out.glob("*.jpg"))), "frames of", total)


if __name__ == "__main__":
    import fiftyone.zoo as foz
    ds = foz.load_zoo_dataset("quickstart-video", max_samples=2, dataset_name="clips", drop_existing_dataset=True)
    Path("data/clips").mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(ds, 1):
        clip = Path(f"data/clips/clip{i}{Path(s.filepath).suffix}")
        shutil.copy(s.filepath, clip)
        cut(clip, Path(f"data/frames/clip{i}"))
