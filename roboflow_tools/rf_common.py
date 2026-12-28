"""Everything the rf_ scripts share: the key, the safety checks, and retries.
python roboflow_tools/rf_common.py            -> check the connection and the project's privacy
python roboflow_tools/rf_common.py create     -> create the private project once

Real Roboflow:   export RF_WORKSPACE=...  RF_PROJECT=...  and ROBOFLOW_API_KEY (read it with read -s)
No account:      export RF_OFFLINE=1   (same commands, a local folder plays the platform)
"""
import os
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def offline():
    return os.environ.get("RF_OFFLINE") == "1"


def redact(text):
    """The SDK puts the key in the URL, so a network error can carry it into your logs."""
    key = os.environ.get("ROBOFLOW_API_KEY")
    return str(text).replace(key, "***") if key else str(text)


def sdk_errors():
    """What a failed SDK call can raise. OSError covers every network error from requests, and unreadable files."""
    if offline():
        from roboflow_tools.rf_offline import Error as ApiError
    else:
        from roboflow.adapters.rfapi import RoboflowError as ApiError
    return ApiError, OSError, RuntimeError, ValueError, LookupError


def check_settings():
    missing = [k for k in ("ROBOFLOW_API_KEY", "RF_WORKSPACE", "RF_PROJECT") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"set {', '.join(missing)} first, or use: export RF_OFFLINE=1")


def workspace():
    check_settings()
    from roboflow import Roboflow
    return Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"]).workspace(os.environ["RF_WORKSPACE"])


def connect():
    if offline():
        from roboflow_tools.rf_offline import OfflineProject
        project = OfflineProject()
    else:
        check_settings()
        try:
            project = workspace().project(os.environ["RF_PROJECT"])
        except sdk_errors() as e:  # the message can hold the raw server reply, or the key
            raise SystemExit(redact(f"cannot open the project: {e}"))
    if project.public:
        raise SystemExit("STOPPED: this project is PUBLIC. Make it private first. Nothing was sent.")
    return project


def retryable(error):
    """Try again only when waiting can help. A 400 or 401 will fail the same way every time."""
    code = getattr(error, "status_code", None)
    return code is None and type(error).__name__ in ("ImageUploadError", "AnnotationSaveError", "ConnectionError", "Timeout") \
        or code == 429 or (code or 0) >= 500


def with_retry[T](call: Callable[[], T], tries: int = 4, wait: float = 1.0, sleep: Callable[[float], None] = time.sleep) -> T:
    attempt = 0
    while True:
        attempt += 1
        try:
            return call()
        except Exception as e:
            if attempt >= tries or not retryable(e):
                raise
            pause = wait * 2 ** (attempt - 1) * (1 + random.random() / 4)
            print(f"  try {attempt} failed ({redact(e)[:80]}). Waiting {pause:.1f}s")
            sleep(pause)


if __name__ == "__main__":
    if "create" in sys.argv:
        if offline():
            raise SystemExit("offline mode needs no project")
        made = workspace().create_project(os.environ["RF_PROJECT"], "object-detection", "Private", "objects")
        print("created", made.id, "| public:", made.public)
    else:
        p = connect()
        print("mode:   ", "OFFLINE (lab/rf_offline)" if offline() else "Roboflow")
        print("project:", p.id, "| type:", p.type, "| public:", p.public)
        print("images: ", p.images, "| classes:", p.classes)
