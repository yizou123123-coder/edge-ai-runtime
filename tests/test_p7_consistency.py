import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from consistency import iou, greedy_match, evaluate

def box(x1, y1, x2, y2, cls=0, score=0.9):
    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "class_id": cls, "score": score,
    }

def test_iou_identical():
    b = box(0, 0, 10, 10)
    assert iou(b, b) == 1.0

def test_iou_disjoint():
    assert iou(box(0, 0, 10, 10), box(20, 20, 30, 30)) == 0.0

def test_iou_containment():
    assert iou(box(0, 0, 10, 10), box(0, 0, 5, 5)) == 0.25

def test_different_class():
    assert not greedy_match(
        [box(0, 0, 10, 10, cls=0)],
        [box(0, 0, 10, 10, cls=1)], 0.5
    )

def test_candidate_used_once():
    a = [box(0, 0, 10, 10), box(0, 0, 10, 10)]
    b = [box(0, 0, 10, 10)]
    assert len(greedy_match(a, b, 0.5)) == 1

def test_empty_frame():
    r = evaluate({}, {}, [0, 1], 0.9)
    assert r["consistency_rate"] == 1.0
    assert r["exact_frame_rate"] == 1.0
    assert r["miss_rate"] == 0.0
    assert r["false_positive_rate"] == 0.0
