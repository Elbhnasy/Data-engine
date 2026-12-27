"""Create a Dataset Version from a settings file and keep a record of it in Git.
python roboflow_tools/rf_version.py create raw          no preprocessing, no augmentation (use this for round trips)
python roboflow_tools/rf_version.py create fit640       Auto-Orient + Fit to 640, no augmentation
python roboflow_tools/rf_version.py create train640     the same, plus flipped copies of the train split (for training only)
python roboflow_tools/rf_version.py health              what the platform says about the dataset
"""
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import read_json, write_json
from roboflow_tools.rf_common import connect, redact

LOG = Path("rf-versions.json")
FIT = {"auto-orient": True, "resize": {"width": 640, "height": 640, "format": "Fit (black edges) in"}}
RECIPES = {
    "raw": {"preprocessing": {}, "augmentation": {}},
    "fit640": {"preprocessing": FIT, "augmentation": {}},
    "train640": {"preprocessing": FIT, "augmentation": {"flip": {"horizontal": True, "vertical": False}, "image": {"versions": 2}}},
}

if __name__ == "__main__":
    project = connect()
    if sys.argv[1] == "health":
        print(json.dumps(project.health(), indent=1))
        raise SystemExit
    name = sys.argv[2]
    try:
        number = project.generate_version({"versionName": name, **RECIPES[name]})
    except RuntimeError as e:
        raise SystemExit(redact(f"no version was made: {e}"))
    log = read_json(LOG) if LOG.exists() else {}
    ledger = read_json("rf-ledger.json")
    log[str(number)] = {"recipe": name, "settings": RECIPES[name], "guideline_version": "v1", "ledger_images": len(ledger),
                        "batches": sorted({r["batch"] for r in ledger.values()})}
    write_json(LOG, log)
    print(f"version {number} ({name}) recorded in {LOG}")
