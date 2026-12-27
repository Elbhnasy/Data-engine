import pytest

from pipeline.formats import coco_to_yolo, from_lines, to_lines, yolo_to_coco


def test_known_example():
    assert coco_to_yolo([100, 50, 200, 100], 1000, 500) == pytest.approx([0.2, 0.2, 0.2, 0.2])


@pytest.mark.parametrize("box", [[0, 0, 10, 10], [333, 77, 51, 209], [990, 490, 10, 10]])
def test_round_trip(box):
    assert yolo_to_coco(coco_to_yolo(box, 1000, 500), 1000, 500) == pytest.approx(box, abs=1)


@pytest.mark.parametrize("box", [[10, 10, 0, 5], [10, 10, 5, -1], [-20, 0, 50, 50], [980, 0, 50, 50]])
def test_bad_boxes_are_rejected(box):
    with pytest.raises(ValueError):
        coco_to_yolo(box, 1000, 500)


def test_unknown_class_is_rejected():
    with pytest.raises(ValueError):
        to_lines([{"label": "cat", "box": [1, 1, 5, 5]}], ["person"], 100, 100)


def test_empty_image_is_fine():
    assert to_lines([], ["person"], 100, 100) == []


def test_swapped_class_order_changes_the_meaning():
    line = to_lines([{"label": "person", "box": [1, 1, 5, 5]}], ["person", "car"], 100, 100)
    assert from_lines(line, ["car", "person"], 100, 100)[0]["label"] == "car"
