"""Download one Dataset Version, prove it is complete, and only then give it its final name.
python roboflow_tools/rf_pull.py 1                    -> exports/rf_v1 (COCO)
python roboflow_tools/rf_pull.py 1 --format yolo26    -> exports/rf_v1_yolo26
python roboflow_tools/rf_pull.py 1 --batch work_a     -> also joins that batch into reviewed-rf.json
"""
import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import load
from pipeline.lib import read_csv, read_json, write_json
from roboflow_tools.rf_common import connect, redact, with_retry

DONE = "download.json"


def fingerprint(folder):
    """One hash for all label files. Images are re-compressed by the platform, so they are only counted."""
    h = hashlib.sha256()
    files = [p for p in sorted(folder.rglob("*")) if p.suffix in (".json", ".txt", ".yaml") and p.name != DONE]
    for p in files:
        h.update(p.relative_to(folder).as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def pull(project, number, fmt="coco"):
    final = Path("exports") / (f"rf_v{number}" + ("" if fmt == "coco" else f"_{fmt}"))
    if (final / DONE).exists():
        if fingerprint(final) != read_json(final / DONE)["labels_sha256"]:
            raise SystemExit(f"{final}: files changed after the download. Move that folder away and pull again.")
        print(f"{final}: already complete")
        return final
    part = final.with_name(final.name + ".part")
    shutil.rmtree(part, ignore_errors=True)  # a half download is never reused
    version = project.version(number)
    with_retry(lambda: version.download(fmt, location=str(part), overwrite=True))
    got = load(part, copies=True)["images"]
    if len(got) < version.images:  # more is normal: augmentation adds copies
        raise SystemExit(f"INCOMPLETE: the version has {version.images} images, {len(got)} arrived. {part} kept for a look.")
    write_json(part / DONE, {"version": number, "format": fmt, "images": len(got), "labels_sha256": fingerprint(part)})
    part.rename(final)
    print(f"{final}: {len(got)} images, {sum(len(r['boxes']) for r in got.values())} boxes")
    return final


def fit_of(number):
    """How to undo this version's resize. An augmented version is refused: its boxes are flipped or cropped."""
    log = read_json("rf-versions.json") if Path("rf-versions.json").exists() else {}
    settings = log.get(str(number), {}).get("settings", {})
    if settings.get("augmentation"):
        raise SystemExit("this version is augmented, so its boxes are not the originals. Join from a 'raw' version.")
    return "letterbox" if settings.get("preprocessing", {}).get("resize", {}).get("format", "").startswith("Fit") else "stretch"


def join(folder, batch, fit="stretch"):
    """Bring labels back to our own ids, in original pixels."""
    from pipeline.roundtrip import undo_resize
    ids = {Path(r["path"]).name: r for r in read_csv("records/manifest.csv")}
    ledger, ds = read_json("rf-ledger.json"), load(folder)["images"]
    want = {n for n, r in ledger.items() if r["batch"] == batch}
    missing = sorted(want - set(ds))
    out = {}
    for n in sorted(want & set(ds)):
        size = (int(ids[n]["width"]), int(ids[n]["height"]))
        out[ids[n]["source_id"]] = {"image": n, "batch": batch, "reviewed": [
            {"label": b["label"], "box": undo_resize(b["box"], (ds[n]["width"], ds[n]["height"]), size, fit)}
            for b in ds[n]["boxes"]]}
    return out, missing


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("version", type=int)
    p.add_argument("--format", default="coco")
    p.add_argument("--batch")
    o = p.parse_args()
    fit = fit_of(o.version) if o.batch else "stretch"
    try:
        folder = pull(connect(), o.version, o.format)
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile) as e:
        raise SystemExit(redact(f"download failed: {e}"))
    if o.batch:
        rows, missing = join(folder, o.batch, fit)
        old = read_json("reviewed-rf.json") if Path("reviewed-rf.json").exists() else {}
        write_json("reviewed-rf.json", {**old, **rows})
        print(f"{o.batch}: {len(rows)} images joined by name, {len(missing)} not in this version {missing[:5]}")
