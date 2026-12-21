"""Tests of the detection mAP, against mmrotate's ``eval_rbbox_map`` and mmdet's ``eval_map``.

The fixture is written by ``scripts/legacy/dump_map_fixtures.py detection`` in the legacy
environment.
"""

from pathlib import Path
from typing import Any

import pytest
import torch

from eosgg.evaluation.detection import (
    DetectionEvaluator,
    average_precision,
    match_detections,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "map_parity_v1.pt"


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    loaded: dict[str, Any] = torch.load(FIXTURE, weights_only=False)
    return loaded


@pytest.mark.parametrize("index", range(5))
def test_map_matches_legacy(reference: dict[str, Any], index: int) -> None:
    case = reference["cases"][index]
    evaluator = DetectionEvaluator(
        reference["num_classes"], mode=case["mode"], pixel_offset=case["pixel_offset"]
    )
    for image in case["images"]:
        evaluator.update(
            image["boxes"], image["labels"], image["scores"], image["gt_boxes"], image["gt_labels"]
        )
    metrics = evaluator.compute()
    assert metrics.num_gts == case["num_gts"]
    assert metrics.num_dets == case["num_dets"]
    # The legacy APs are float32.
    assert metrics.ap == pytest.approx(case["ap"], abs=1e-6)
    assert metrics.mean_ap == pytest.approx(case["mean_ap"], abs=1e-6)
    assert metrics.num_images == len(case["images"])


def test_fixture_covers_the_edge_classes(reference: dict[str, Any]) -> None:
    case = reference["cases"][0]
    assert case["num_gts"][4] == 0 and case["num_dets"][4] > 0  # no ground truth
    assert case["num_gts"][5] > 0 and case["num_dets"][5] == 0  # no detection
    assert 0 < case["mean_ap"] < 1


def test_taken_ground_truth_makes_a_false_positive() -> None:
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0], [6.0, 0.0, 16.0, 10.0]])
    # Detection 1 overlaps gt 0 best (IoU 0.82) and gt 1 too (0.54); detection 0 (higher score)
    # took gt 0 already, so detection 1 is a false positive: no fallback to gt 1.
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 11.0, 10.0], [6.0, 0.0, 16.0, 10.0]])
    scores = torch.tensor([0.9, 0.8, 0.3])
    assert match_detections(boxes, scores, gt).tolist() == [True, False, True]
    # Scores decide, not input order.
    assert match_detections(boxes, torch.tensor([0.1, 0.8, 0.3]), gt).tolist() == [
        False,
        True,
        True,
    ]
    assert match_detections(boxes, scores, gt[:0]).tolist() == [False] * 3
    with pytest.raises(ValueError, match="share the format"):
        match_detections(boxes, scores, torch.zeros(1, 5))


def test_average_precision_modes() -> None:
    recall = torch.tensor([0.5, 0.5, 1.0])
    precision = torch.tensor([1.0, 0.5, 2 / 3])
    # Area: 0.5 * 1 + 0.5 * 2/3. 11 points: 6 points at 1 (recall <= 0.5), 5 at 2/3.
    assert average_precision(recall, precision, "area") == pytest.approx(0.5 + 1 / 3)
    assert average_precision(recall, precision, "11points") == pytest.approx((6 + 5 * 2 / 3) / 11)
    assert average_precision(recall[:0], precision[:0]) == 0.0
    with pytest.raises(ValueError, match="mode"):
        average_precision(recall, precision, "voc")  # type: ignore[arg-type]


def test_evaluator_ignores_unknown_labels_and_summarises() -> None:
    evaluator = DetectionEvaluator(num_classes=2)
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    evaluator.update(boxes, torch.tensor([1, 0]), torch.tensor([0.9, 0.8]), gt, torch.tensor([1]))
    metrics = evaluator.compute()
    assert metrics.ap == [1.0, 0.0] and metrics.num_dets == [1, 0]
    assert metrics.mean_ap == 1.0  # class 2 has no ground truth
    text = metrics.summary(["ship", "dock"])
    assert "ship" in text and "100.00" in text and "1 images" in text
    with pytest.raises(ValueError, match="mode"):
        DetectionEvaluator(num_classes=2, mode="voc")  # type: ignore[arg-type]
