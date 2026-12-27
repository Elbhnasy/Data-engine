import copy

import pytest

from pipeline.gate import find_errors, find_leaks

GOOD = {"classes": ["person"], "records": [
    {"source_id": "a", "group_id": "a", "split": "dev", "boxes": [{"label": "person", "box": [1, 1, 20, 20]}]},
    {"source_id": "b", "group_id": "b", "split": "dev", "boxes": []}]}
SIZE = {"a": (100, 100), "b": (100, 100)}
SPLITS = {"holdout": ["h.jpg"], "group_id": {"h.jpg": "h"}}


def test_good_data_passes():
    assert find_errors(GOOD, SIZE, ["person"]) == [] and find_leaks(GOOD, SPLITS) == []


@pytest.mark.parametrize("change", [
    lambda d: d["records"][0]["boxes"][0].update(label="persn"),
    lambda d: d["records"][0]["boxes"][0].update(box=[90, 0, 50, 50]),
    lambda d: d["records"][0]["boxes"][0].update(box=[5, 5, 0, 5]),
    lambda d: d["records"].append(d["records"][0]),
    lambda d: d.update(classes=["car", "person"]),
    lambda d: d["records"][0].update(source_id="zzz"),
])
def test_bad_data_is_stopped(change):
    d = copy.deepcopy(GOOD)
    change(d)
    assert find_errors(d, SIZE, ["person"])


def test_leak_is_stopped():
    d = copy.deepcopy(GOOD)
    d["records"][0]["group_id"] = "h"
    assert find_leaks(d, SPLITS)
