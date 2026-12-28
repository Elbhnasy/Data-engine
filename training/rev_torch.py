"""PyTorch revision. The same dataset you built, read and trained without Ultralytics.
python training/rev_torch.py data        transforms v2 on image and boxes together, and what each worker costs or saves
python training/rev_torch.py seed        two runs with one seed must see the same batches
python training/rev_torch.py train 20    20 steps of a torchvision detector, with a checkpoint you can resume
python training/rev_torch.py profile     where the time goes: loading or computing
"""
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import load

ROOT = Path("exports/yolo_gt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAKE_BOXES: Callable[..., torch.Tensor] = tv_tensors.BoundingBoxes  # its own type hints miss format and canvas_size


class Boxes(Dataset):
    """One item = (image, target). Boxes are tv_tensors, so v2 moves them together with the pixels."""
    def __init__(self, root, split, transform=None):
        data = load(root)["images"]
        self.items = [(n, i["boxes"]) for n, i in sorted(data.items()) if i["split"] == split]
        self.folder, self.transform = Path(root) / split / "images", transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        name, boxes = self.items[k]
        image = tv_tensors.Image(decode_image(str(self.folder / name), mode=ImageReadMode.RGB, apply_exif_orientation=True))
        xywh = torch.tensor([b["box"] for b in boxes], dtype=torch.float32).reshape(-1, 4)  # reshape keeps empty images valid
        xyxy = v2.functional.convert_bounding_box_format(xywh, tv_tensors.BoundingBoxFormat.XYWH, tv_tensors.BoundingBoxFormat.XYXY)
        height, width = image.shape[-2:]
        target = {"boxes": MAKE_BOXES(xyxy, format="XYXY", canvas_size=(height, width)),
                  "labels": torch.ones(len(boxes), dtype=torch.int64)}  # 0 is background in torchvision detectors
        return self.transform(image, target) if self.transform else (image, target)


def transform(train):
    steps = [v2.RandomHorizontalFlip(0.5), v2.RandomPhotometricDistort(p=0.5)] if train else []
    return v2.Compose([*steps, v2.ToDtype(torch.float32, scale=True), v2.SanitizeBoundingBoxes()])  # sanitize last: it drops broken boxes


def collate(batch):
    return tuple(zip(*batch))  # images have different sizes, so keep lists


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32  # PyTorch seeds torch in each worker. NumPy and random are your job
    np.random.seed(seed)
    random.seed(seed)


def loader(split="train", workers=0, seed=0, batch=4):
    g = torch.Generator().manual_seed(seed)
    more = {"persistent_workers": True, "prefetch_factor": 2} if workers else {}
    return DataLoader(Boxes(ROOT, split, transform(split == "train")), batch_size=batch, shuffle=split == "train", num_workers=workers,
                      collate_fn=collate, worker_init_fn=seed_worker, generator=g, pin_memory=DEVICE == "cuda", **more)


def data():
    ds = Boxes(ROOT, "train")
    image, target = next(x for x in (ds[i] for i in range(len(ds))) if len(x[1]["boxes"]))
    _, moved = v2.RandomHorizontalFlip(1.0)(image, target)
    print("before", target["boxes"][0].tolist(), "\nafter ", moved["boxes"][0].tolist(), "\nwidth ", image.shape[-1])
    assert abs(target["boxes"][0][0] + moved["boxes"][0][2] - image.shape[-1]) < 1e-3, "the box did not follow the pixels"
    for w in (0, 2):
        dl = loader(workers=w)
        for epoch in (1, 2):  # the first epoch also pays for starting the workers
            t = time.perf_counter()
            n = sum(len(images) for images, _ in dl)
            print(f"workers={w} epoch={epoch}: {n / (time.perf_counter() - t):6.1f} images/s")


def seed():
    first = lambda s: [t["boxes"].sum().item() for _, targets in loader(workers=2, seed=s) for t in targets]
    a, b, c = first(0), first(0), first(1)
    print("same seed, same batches:", a == b, "| other seed, same batches:", a == c)
    assert a == b and a != c


def model():
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as W,
    )
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = fasterrcnn_mobilenet_v3_large_320_fpn(weights=W.DEFAULT)
    old = m.roi_heads.box_predictor
    assert isinstance(old, FastRCNNPredictor)
    m.roi_heads.box_predictor = FastRCNNPredictor(old.cls_score.in_features, 2)  # background + person
    return m.to(DEVICE)


def step(m, opt, scaler, images, targets):
    images = [i.to(DEVICE, non_blocking=True) for i in images]
    targets = [{k: v.to(DEVICE, non_blocking=True) for k, v in t.items()} for t in targets]
    with torch.amp.autocast(DEVICE, enabled=DEVICE == "cuda"):  # on CPU this example stays in float32
        loss: torch.Tensor = sum(m(images, targets).values(), torch.zeros((), device=DEVICE))
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)  # clip after unscale_, or you clip the wrong numbers
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return loss.item()


def train(steps):
    torch.manual_seed(0)
    m, path = model(), Path("lab/rev_torch.pt")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    scaler, losses, done = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda"), [], 0
    if path.exists():
        saved = torch.load(path, map_location=DEVICE, weights_only=True)  # refuses anything that is not plain tensors and numbers
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scaler"])
        done = saved["step"]
        print("resumed from step", done)
    m.train()
    while len(losses) < steps:
        for images, targets in loader(seed=done + len(losses)):
            losses.append(step(m, opt, scaler, images, targets))
            if len(losses) == steps:
                break
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": done + steps}, path)
    k = max(1, steps // 4)
    print(f"loss: first {k} steps {sum(losses[:k]) / k:.3f}, last {k} steps {sum(losses[-k:]) / k:.3f} -> {path}")


def profile():
    from torch.profiler import ProfilerActivity, profile, record_function, schedule
    m, it = model().train(), iter(loader())
    opt, scaler = torch.optim.AdamW(m.parameters(), lr=1e-4), torch.amp.GradScaler(DEVICE, enabled=False)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEVICE == "cuda" else [])
    with profile(activities=acts, schedule=schedule(wait=1, warmup=1, active=3)) as prof:
        for _ in range(5):
            with record_function("## load"):
                images, targets = next(it)
            with record_function("## train step"):
                step(m, opt, scaler, images, targets)
            prof.step()
    total = {e.key: e.cpu_time_total / 1000 / 3 for e in prof.key_averages() if e.key.startswith("## ")}
    print({k[3:]: f"{v:.0f} ms" for k, v in total.items()})
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=6, max_name_column_width=40))


if __name__ == "__main__":
    cmd = sys.argv[1]
    train(int(sys.argv[2]) if len(sys.argv) > 2 else 20) if cmd == "train" else {"data": data, "seed": seed, "profile": profile}[cmd]()
