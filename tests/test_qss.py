"""Tests for the Roboflow and QSS scripts. No account, no network: a small local server answers the real SDK."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from pipeline.adapters import (
    coco_dict,
    load,
    original_name,
    root_categories,
    write_cvat_yolo,
)
from pipeline.leak_check import assign, problems
from pipeline.qa_objects import f1, objects
from pipeline.roundtrip import compare, plant, undo_resize
from pipeline.version_diff import diff
from roboflow_tools.rf_common import redact, retryable, with_retry

HERE = str(Path(__file__).resolve().parents[1])
BOX = {"label": "person", "box": [10.0, 20.0, 30.0, 40.0]}


def ds(**images):
    return {"classes": ["person"], "images": {n + ".jpg": {"width": 100, "height": 200, "split": "train", "path": None, "boxes": b}
                                             for n, b in images.items()}}


@pytest.mark.parametrize("exported,extra,name", [
    ("000002_jpg.rf.abc123.jpg", None, "000002.jpg"), ("my.cam_png.rf.9f.jpg", None, "my.cam.png"),
    ("x.jpg", {"name": "real.jpg"}, "real.jpg"), ("train/plain.jpg", None, "plain.jpg")])
def test_original_name(exported, extra, name):
    assert original_name(exported, extra) == name


def test_empty_root_category_is_dropped_but_a_real_class_zero_is_kept():
    cats = [{"id": 0, "name": "objects", "supercategory": "none"}, {"id": 1, "name": "person", "supercategory": "objects"}]
    assert root_categories({"categories": cats, "annotations": []}) == {0}
    real = [{"id": 0, "name": "person", "supercategory": "none"}, {"id": 1, "name": "car", "supercategory": "none"}]
    assert root_categories({"categories": real, "annotations": [{"category_id": 1}]}) == set()


@pytest.mark.parametrize("kind,field", [("drop", "lost"), ("swap", "relabeled"), ("rename", "missing_images"),
                                        ("shift", "moved"), ("yolo", "lost")])
def test_every_planted_fault_is_found(kind, field):
    good = ds(a=[BOX], b=[])
    assert compare(good, good)["ok"]
    report = compare(good, plant(good, kind)[0])
    assert not report["ok"] and report[field]


@pytest.mark.parametrize("fit,box", [("stretch", [64, 64, 192, 128]), ("letterbox", [192, 64, 96, 128])])
def test_resize_is_undone(fit, box):
    assert undo_resize(box, (640, 640), (100, 200), fit) == pytest.approx([10, 20, 30, 40])


def test_cvat_yolo_zip_round_trip(tmp_path):
    pytest.importorskip("yaml")
    before = ds(a=[BOX], b=[])
    write_cvat_yolo(before, tmp_path / "x.zip")
    after = load(tmp_path / "x.zip", sizes={"a.jpg": (100, 200), "b.jpg": (100, 200)})
    assert compare(before, after)["ok"]


def test_coco_round_trip_and_same_name_twice(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps(coco_dict(ds(a=[BOX], b=[]))))
    assert compare(ds(a=[BOX], b=[]), load(f))["ok"]
    data = coco_dict(ds(a=[BOX]))
    data["images"].append(dict(data["images"][0], id=9, file_name="batch2/a.jpg"))
    f.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="twice"):
        load(f)


def test_diff_and_object_quality():
    old, new = ds(a=[BOX], b=[]), ds(a=[BOX, {"label": "person", "box": [60, 60, 20, 20]}], c=[])
    d = diff(old, new)
    assert (d["images_added"], d["images_removed"], len(d["boxes_added"])) == (["c.jpg"], ["b.jpg"], 1)
    rows = objects(old["images"], new["images"])
    assert sorted(r["result"] for r in rows) == ["extra", "ok"] and f1(rows) == pytest.approx(0.667)


def test_groups_and_holdout():
    group = {f"{i}.jpg": f"g{i // 2}" for i in range(20)}
    split = assign(group, {n: True for n in group})
    assert not problems(split, set(), group) and 0 < sum(v == "valid" for v in split.values()) < 10
    assert problems({"0.jpg": "train", "1.jpg": "valid"}, set(), group)
    assert problems({"0.jpg": "train"}, {"0.jpg"}, group)


def test_validator_rows():
    from pipeline.validate_ds import yolo_rows
    text = "0 .5 .5 .1 .1\n0 .5 .5 .1 .1\n0 320 240 50 50\n0 .5 .5 0 .1\n0 .99 .5 .2 .1\n0 1 2\n0.5 .5 .5 .1 .1"
    kinds = [k for _, k, _, _ in yolo_rows(text) if k]
    assert kinds == ["duplicate_box", "pixel_coordinates", "empty_box", "outside_image", "bad_row", "bad_row"]


def test_unknown_platform_format_is_recognised():
    from annotations.local_platform import probe
    known = ds(a=[BOX], b=[{"label": "person", "box": [50, 100, 20, 60]}])["images"]
    rows = [("a.jpg", "P", [100, 100, 300, 400]), ("b.jpg", "P", [500, 500, 800, 700])]  # y1 x1 y2 x2 out of 1000
    assert probe(rows, known)[0] == (1.0, "y1 x1 y2 x2", "ratio 0-1000")


class Fault(Exception):
    def __init__(self, code):
        super().__init__(str(code))
        self.status_code = code


@pytest.mark.parametrize("code,tries", [(503, 3), (429, 3), (400, 1), (401, 1)])
def test_retry_only_when_waiting_helps(code, tries):
    calls = []

    def call():
        calls.append(1)
        raise Fault(code)
    with pytest.raises(Fault):
        with_retry(call, tries=3, sleep=lambda s: None)
    assert len(calls) == tries and retryable(Fault(code)) == (tries > 1)


def test_deleted_cvat_task_is_sent_again(tmp_path, monkeypatch):
    pytest.importorskip("cvat_sdk")
    pytest.importorskip("PIL")
    from types import SimpleNamespace as NS

    from cvat_sdk.api_client.exceptions import NotFoundException

    from annotations import cvat_push
    if not hasattr(cvat_push, "NotFoundException"):
        pytest.skip("annotations/cvat_push.py is the old version: run the fix in Roboflow Setup")
    monkeypatch.chdir(tmp_path)
    Path("roundtrip.json").write_text('{"b": {"task_id": 1}}')
    Path("batches.json").write_text('{"b": []}')
    Path("data").mkdir()
    Path("data/pred.json").write_text("{}")

    def gone(_):
        raise NotFoundException(status=404)
    client = NS(tasks=NS(retrieve=gone, create_from_data=lambda **k: NS(id=2)))
    assert cvat_push.push(client, "b") == 2


# --- the real Roboflow SDK against a local server -------------------------------------------------------------------

class Server(BaseHTTPRequestHandler):
    seen, plan, images, labels = [], [], {}, {}

    def log_message(self, format, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/ws":
            return self.reply(200, {"workspace": {"name": "ws", "url": "ws", "projects": [], "members": []}})
        self.reply(200, {"workspace": {"url": "ws"}, "versions": [], "project": {
            "annotation": "objects", "classes": {}, "colors": {}, "created": 0, "id": "ws/demo", "images": 0, "name": "demo",
            "public": os.environ.get("TEST_PUBLIC") == "1" or type(self).public, "splits": {}, "type": "object-detection",
            "unannotated": 0, "updated": 0}})
    public = False

    def do_POST(self):
        url, body = urlparse(self.path), self.rfile.read(int(self.headers["Content-Length"]))
        cls = type(self)
        cls.seen.append((url.path, parse_qs(url.query), body))
        if cls.plan:
            code = cls.plan.pop(0)
            if code != 200:
                return self.reply(code, {"error": {"message": f"planned {code}"}})
        if url.path.endswith("/upload"):
            key = hash(body.split(b"\r\n\r\n")[-1][:500])
            new = key not in cls.images
            cls.images.setdefault(key, f"img{len(cls.images)}")
            return self.reply(200, {"id": cls.images[key], "success": True} if new else {"id": cls.images[key], "duplicate": True})
        image, over = url.path.split("/")[-1], "overwrite" in parse_qs(url.query)
        if image in cls.labels and not over:
            return self.reply(409, {"error": {"message": "This image was already annotated."}})
        cls.labels[image] = json.loads(body)["annotationFile"]
        self.reply(200, {"success": True})


@pytest.fixture
def project(tmp_path):
    """A tiny project folder, plus a function that runs one of our scripts against the local server."""
    pytest.importorskip("roboflow")
    image = pytest.importorskip("PIL.Image")
    import hashlib

    from pipeline.lib import write_csv, write_json
    Server.seen, Server.plan, Server.images, Server.labels, Server.public = [], [], {}, {}, False
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rows, gt = [], {}
    (tmp_path / "data/images").mkdir(parents=True)
    for i in range(4):
        f = tmp_path / f"data/images/{i}.jpg"
        image.new("RGB", (100, 80), (i * 60, 0, 0)).save(f)
        gt[f.name] = [{"label": "person", "box": [5, 5, 20 + i, 30]}] if i else []
        rows.append({"source_id": str(i), "path": f"data/images/{f.name}", "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                     "width": 100, "height": 80, "status": "accepted"})
    write_csv(tmp_path / "records/manifest.csv", rows, list(rows[0]))
    write_json(tmp_path / "data/gt.json", gt)
    write_json(tmp_path / "data/split.json", {"dev": ["0.jpg", "1.jpg", "2.jpg"], "holdout": ["3.jpg"]})
    write_json(tmp_path / "batches.json", {"b": ["0.jpg", "1.jpg", "2.jpg"], "bad": ["2.jpg", "3.jpg"]})

    def run(*args, **env):
        e = {**os.environ, "API_URL": f"http://127.0.0.1:{server.server_port}", "ROBOFLOW_API_KEY": "SECRET123", "PYTHONPATH": HERE,
             "RF_WORKSPACE": "ws", "RF_PROJECT": "demo", "RF_OFFLINE": "0", "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1", **env}
        return subprocess.run([sys.executable, *(str(Path(HERE) / a) if a.endswith(".py") else a for a in args)],
                              cwd=tmp_path, env=e, capture_output=True, text=True, timeout=120, check=False)
    yield run
    server.shutdown()


def test_real_sdk_upload_retry_resume_and_rerun(project):
    Server.plan = [503, 200, 200]  # first upload fails once, then works
    first = project("roboflow_tools/rf_push.py", "b", "--fail-after", "2")
    assert "CONNECTION LOST after 2" in first.stderr, first.stdout + first.stderr
    second, third = project("roboflow_tools/rf_push.py", "b"), project("roboflow_tools/rf_push.py", "b")
    assert "'sent': 1, 'already there': 2" in second.stdout, second.stdout + second.stderr
    assert "'sent': 0, 'already there': 3" in third.stdout and len(Server.images) == 3
    upload = next(b for p, q, b in Server.seen if p.endswith("/upload"))
    assert b'"source_id": "0"' in upload and b"group_id" in upload


def test_real_sdk_bad_image_is_reported_not_hidden(project):
    Server.plan = [400]
    r = project("roboflow_tools/rf_push.py", "b")
    assert r.returncode == 1 and "FAILED 0.jpg" in r.stdout and "'failed': 1" in r.stdout
    assert "'sent': 1" in project("roboflow_tools/rf_push.py", "b").stdout  # the failed one is retried next time


def test_real_sdk_corrected_labels_need_overwrite(project, tmp_path):
    from pipeline.lib import read_json, write_json
    project("roboflow_tools/rf_push.py", "b")
    gt = read_json(tmp_path / "data/gt.json")
    gt["1.jpg"][0]["box"][0] = 9
    write_json(tmp_path / "data/gt.json", gt)
    assert "'labels ignored': 1" in project("roboflow_tools/rf_push.py", "b").stdout
    r = project("roboflow_tools/rf_push.py", "b", "--overwrite")
    assert "'labels updated': 1" in r.stdout and any("<xmin>9</xmin>" in v for v in Server.labels.values())


def test_holdout_and_public_projects_are_refused(project):
    held = project("roboflow_tools/rf_push.py", "bad")
    assert "holdout images" in held.stderr
    Server.public = True
    public = project("roboflow_tools/rf_push.py", "b")
    assert "PUBLIC" in public.stderr and not Server.seen


def test_key_never_reaches_the_output(project, monkeypatch):
    r = project("roboflow_tools/rf_push.py", "b", API_URL="http://127.0.0.1:9")  # nothing listens there
    assert r.returncode != 0 and "SECRET123" not in r.stdout + r.stderr
    monkeypatch.setenv("ROBOFLOW_API_KEY", "SECRET123")
    assert redact("url?api_key=SECRET123&x") == "url?api_key=***&x"


def test_offline_download_interrupted_then_complete(project, tmp_path):
    for args in (["roboflow_tools/rf_push.py", "b"], ["roboflow_tools/rf_version.py", "create", "raw"]):
        r = project(*args, RF_OFFLINE="1")
        assert r.returncode == 0, r.stdout + r.stderr
    (tmp_path / "exports/rf_v1.part").mkdir(parents=True)  # what a cut download leaves behind
    r = project("roboflow_tools/rf_pull.py", "1", "--batch", "b", RF_OFFLINE="1")
    assert "3 images joined by name, 0 not" in r.stdout, r.stdout + r.stderr
    assert not (tmp_path / "exports/rf_v1.part").exists()
    assert project("roboflow_tools/rf_version.py", "create", "train640", RF_OFFLINE="1").returncode == 0
    copies = project("roboflow_tools/rf_pull.py", "2", RF_OFFLINE="1")
    assert "6 images" in copies.stdout, copies.stdout + copies.stderr  # 3 images, each with a flipped copy
    assert "augmented" in project("roboflow_tools/rf_pull.py", "2", "--batch", "b", RF_OFFLINE="1").stderr
    assert project("roboflow_tools/rf_version.py", "create", "fit640", RF_OFFLINE="1").returncode == 0
    assert project("roboflow_tools/rf_pull.py", "3", "--batch", "b", RF_OFFLINE="1").returncode == 0
    same = project("pipeline/roundtrip.py", "compare", "exports/rf_v1", "exports/rf_v3", "--fit", "letterbox")
    assert "ROUND TRIP OK" in same.stdout and "BROKEN" in project("pipeline/roundtrip.py", "compare", "exports/rf_v1", "exports/rf_v3").stdout
    label = next((tmp_path / "exports/rf_v1").rglob("_annotations.coco.json"))
    label.write_text(label.read_text().replace("person", "persn"))
    assert "changed after the download" in project("roboflow_tools/rf_pull.py", "1", RF_OFFLINE="1").stderr


def tiny_dataset(root, line="0 0.5 0.5 0.2 0.2"):
    for split in ("train", "valid"):
        (root / split / "labels").mkdir(parents=True)
        (root / split / "labels" / "a.txt").write_text(line)
    (root / "data.yaml").write_text("names:\n  0: person\n")
    return root


def test_the_digest_sees_one_changed_number_and_ignores_the_cache(tmp_path):
    from training.ml_track import digest
    a, b = tiny_dataset(tmp_path / "a"), tiny_dataset(tmp_path / "b")
    assert digest(a, "train") == digest(b, "train")  # the folder name does not matter
    (b / "train" / "labels.cache").write_text("x")
    assert digest(a, "train") == digest(b, "train")
    (b / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.3")
    assert digest(a, "train") != digest(b, "train") and digest(a, "valid") == digest(b, "valid")


@pytest.mark.parametrize("old, new, verdict", [
    ([0.10, 0.12], [0.30, 0.31], "better"), ([0.30, 0.31], [0.10, 0.12], "worse"),
    ([0.10, 0.26], [0.12, 0.33], "no clear difference"), ([0.10], [0.90], "need 2+ seeds")])
def test_a_gain_smaller_than_the_seed_spread_is_not_a_gain(old, new, verdict):
    from training.ml_track import summarize
    rows = summarize([{"recall": v} for v in old], [{"recall": v} for v in new])
    assert [r["verdict"] for r in rows] == [verdict]


def test_runs_with_another_exam_are_not_compared():
    from types import SimpleNamespace as N

    from training.ml_track import fair
    run = lambda exam, size: N(data=N(tags={"exam_digest": exam}, params={"cfg.imgsz": size}))
    assert fair(run("x", "320"), run("x", "320")) == []
    assert len(fair(run("x", "320"), run("y", "640"))) == 2


def test_reviewed_train_never_touches_the_exam(tmp_path, monkeypatch):
    from training.u_dataset import labels
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    Path("data/gt.json").write_text(json.dumps({"t.jpg": [BOX], "v.jpg": [BOX]}))
    Path("reviewed.json").write_text(json.dumps({n: {"image": n, "reviewed": []} for n in ("t.jpg", "v.jpg")}))
    split = {"t.jpg": "train", "v.jpg": "valid"}
    everywhere, train_only = labels("reviewed", split), labels("reviewed-train", split)
    assert everywhere == ({"t.jpg": [], "v.jpg": []}, 2)
    assert train_only == ({"t.jpg": [], "v.jpg": [BOX]}, 1)
