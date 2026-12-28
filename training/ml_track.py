"""MLflow for days 4, 14 and 17: which dataset produced which result, and is the difference real?
python training/ml_track.py baseline exports/yolo_gt                          day 4:  one run, no training
python training/ml_track.py train exports/yolo_gt --epochs 3 --seeds 0 1      day 4 and 17: one run per seed
python training/ml_track.py dataset exports/yolo_gt --parent exports/yolo_draft --files version-diff.json     day 14
python training/ml_track.py compare exports/yolo_draft exports/yolo_gt        day 17: means, spread, verdict
python training/ml_track.py failures exports/yolo_draft exports/yolo_gt       day 17: which images got better or worse
python training/ml_track.py ui                                                prints the command that opens the UI
Everything stays in lab/ (never in Git): lab/mlflow.db and lab/mlartifacts.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import warnings
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import read_csv, read_json, write_csv, write_json

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
warnings.filterwarnings("ignore", module="mlflow")
STORE, FILES, EXPERIMENT = "sqlite:///lab/mlflow.db", Path("lab/mlartifacts"), "person-detection-data"
SAME = ("exam_digest", "cfg.epochs", "cfg.imgsz", "cfg.weights", "cfg.ultralytics")  # must match before two datasets are compared
SHOWN = ("recall", "precision", "small_recall")


def setup():
    import mlflow
    Path("lab").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", STORE))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=FILES.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def digest(root, split):
    """Changes when an image, a label or the class list changes. File dates and folder names do not matter."""
    h = hashlib.sha256((Path(root) / "data.yaml").read_bytes())
    for p in sorted((Path(root) / split).rglob("*")):
        if p.is_file() and p.suffix != ".cache":
            h.update(p.relative_to(root).as_posix().encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def table(root, split):
    """One row per image: what MLflow stores as the dataset's schema and profile."""
    import pandas as pd
    rows = [r for r in read_csv(Path(root) / "expected.csv") if r["split"] == split]
    boxes = lambda n: len((Path(root) / split / "labels" / (Path(n).stem + ".txt")).read_text().split("\n")) \
        if (Path(root) / split / "labels" / (Path(n).stem + ".txt")).stat().st_size else 0
    return pd.DataFrame([{"image": r["image"], "sha256": r["sha256"], "group_id": r["group_id"], "boxes": boxes(r["image"])} for r in rows])


def log_data(mlflow, root):
    """The training part and the exam are two inputs with two digests."""
    found = {}
    for split, context in (("train", "training"), ("valid", "evaluation")):
        df, found[context] = table(root, split), digest(root, split)
        data = mlflow.data.from_pandas(df, source=str(root), name=f"{Path(root).name}-{split}", digest=found[context])
        mlflow.log_input(data, context=context)
        mlflow.log_metrics({f"data.{split}_images": len(df), f"data.{split}_boxes": sum(int(n) for n in df["boxes"])})
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    mlflow.set_tags({"dataset": Path(root).name, "dataset_digest": found["training"], "exam_digest": found["evaluation"],
                     "code_commit": commit or "none"})
    return found


def result(mlflow, model, root, imgsz):
    from training.u_train import errors
    scores = errors(model, Path(root) / "data.yaml", imgsz)
    mlflow.log_metrics({f"exam.{k}": v for k, v in scores.items() if v is not None})
    mlflow.log_artifact("lab/u_errors.csv", "errors")
    return scores


def config(mlflow, epochs, imgsz, seed):
    import ultralytics

    from training.u_train import WEIGHTS
    mlflow.log_params({"cfg.epochs": epochs, "cfg.imgsz": imgsz, "cfg.weights": WEIGHTS, "cfg.ultralytics": ultralytics.__version__,
                       "cfg.seed": seed})


def baseline(root, imgsz):
    from ultralytics import YOLO

    from training.u_train import WEIGHTS
    mlflow = setup()
    with mlflow.start_run(run_name=f"baseline-{Path(root).name}", tags={"kind": "baseline"}) as run:
        log_data(mlflow, root)
        config(mlflow, 0, imgsz, "none")
        print(run.info.run_id, result(mlflow, YOLO(WEIGHTS), root, imgsz))


def train(root, epochs, imgsz, seeds):
    from training.u_train import fit
    mlflow = setup()
    for seed in seeds:
        name = f"{Path(root).name}-s{seed}"
        # Ultralytics logs its epoch metrics and weights into the run that is already open
        with mlflow.start_run(run_name=name, tags={"kind": "train"}) as run:
            log_data(mlflow, root)
            config(mlflow, epochs, imgsz, seed)
            print(name, run.info.run_id, result(mlflow, fit(Path(root) / "data.yaml", epochs, imgsz, seed, name), root, imgsz))


def dataset(root, parent, files):
    mlflow = setup()
    with mlflow.start_run(run_name=f"dataset-{Path(root).name}", tags={"kind": "dataset"}):
        found = log_data(mlflow, root)
        lineage = {"dataset": str(root), "digest": found["training"], "parent": str(parent) if parent else None,
                   "parent_digest": digest(parent, "train") if parent else None}
        for key, f in (("release", "release/release-manifest.json"), ("roboflow_versions", "rf-versions.json"), ("split", "rf-splits.json")):
            lineage[key] = hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] if Path(f).exists() else None
        mlflow.set_tags({"parent_digest": lineage["parent_digest"] or "none"})
        mlflow.log_dict(lineage, "lineage.json")
        for f in files:
            mlflow.log_artifact(f, "evidence")
        write_json("dataset-lineage.json", {**(read_json("dataset-lineage.json") if Path("dataset-lineage.json").exists() else {}),
                                            Path(root).name: lineage})
        print(lineage)


def runs_of(mlflow, root):
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["attributes.start_time DESC"], output_format="list",
                              filter_string=f"tags.kind = 'train' and tags.dataset_digest = '{digest(root, 'train')}' "
                                            "and attributes.status = 'FINISHED'")
    latest = {}
    for r in runs:  # the newest run for each seed
        latest.setdefault(r.data.params["cfg.seed"], r)
    if not latest:
        raise SystemExit(f"no finished training run for the current content of {root}")
    return list(latest.values())


def summarize(old, new):
    """old and new are lists of {metric: value}, one per seed. A gain smaller than the seed spread proves nothing."""
    out = []
    for m in SHOWN:
        a, b = [r[m] for r in old if m in r], [r[m] for r in new if m in r]
        if not a or not b:
            continue
        gain, spread = sum(b) / len(b) - sum(a) / len(a), max(max(a) - min(a), max(b) - min(b))
        enough = min(len(a), len(b)) >= 2
        verdict = "need 2+ seeds" if not enough else "better" if gain > spread else "worse" if -gain > spread else "no clear difference"
        out.append({"metric": m, "old_mean": round(sum(a) / len(a), 3), "new_mean": round(sum(b) / len(b), 3), "gain": round(gain, 3),
                    "seed_spread": round(spread, 3), "runs": f"{len(a)} vs {len(b)}", "verdict": verdict})
    return out


def fair(a, b):
    """The settings that differ between two runs and make the comparison meaningless."""
    get = lambda r, k: r.data.tags.get(k) or r.data.params.get(k)
    return [f"{k}: {get(a, k)} vs {get(b, k)}" for k in SAME if get(a, k) != get(b, k)]


def compare(old, new):
    mlflow = setup()
    a, b = runs_of(mlflow, old), runs_of(mlflow, new)
    unfair = sorted({x for r in a for s in b for x in fair(r, s)})
    if unfair:
        raise SystemExit("NOT COMPARABLE\n  " + "\n  ".join(unfair))
    scores = lambda runs: [{k[5:]: v for k, v in r.data.metrics.items() if k.startswith("exam.")} for r in runs]
    rows = summarize(scores(a), scores(b))
    write_csv("mlflow-compare.csv", [{"old": Path(old).name, "new": Path(new).name, **r} for r in rows], ["old", "new", *rows[0]])
    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items()))


def failures(old, new):
    from mlflow.artifacts import download_artifacts
    mlflow = setup()

    def worst(root):
        count = {}
        runs = runs_of(mlflow, root)
        for r in runs:
            f = download_artifacts(run_id=r.info.run_id, artifact_path="errors/u_errors.csv", dst_path="lab/mltmp")
            for row in read_csv(f):
                count[row["image"]] = count.get(row["image"], 0) + (int(row["missed"]) + int(row["extra"])) / len(runs)
        return count
    a, b = worst(old), worst(new)
    rows = sorted(({"image": n, "old_errors": round(a.get(n, 0), 2), "new_errors": round(b.get(n, 0), 2),
                    "change": round(b.get(n, 0) - a.get(n, 0), 2), "cause": ""} for n in set(a) | set(b)), key=lambda r: (r["change"], r["image"]))
    rows = [r for r in rows if r["change"]]
    write_csv("mlflow-failures.csv", rows, ["image", "old_errors", "new_errors", "change", "cause"])
    print(f"mlflow-failures.csv: {sum(r['change'] < 0 for r in rows)} images improved, {sum(r['change'] > 0 for r in rows)} got worse")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["baseline", "train", "dataset", "compare", "failures", "ui"])
    p.add_argument("data", nargs="*")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--parent")
    p.add_argument("--files", nargs="*", default=[])
    o = p.parse_args()
    if o.command == "ui":
        print(f"python -m mlflow ui --backend-store-uri {STORE} --port 5000")
    elif o.command == "baseline":
        baseline(o.data[0], o.imgsz)
    elif o.command == "train":
        train(o.data[0], o.epochs, o.imgsz, o.seeds)
    elif o.command == "dataset":
        dataset(o.data[0], o.parent, o.files)
    else:
        {"compare": compare, "failures": failures}[o.command](*o.data)
