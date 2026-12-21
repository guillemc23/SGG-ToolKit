"""Tests for the SGDet object selection and class assignment."""

import pytest
import torch

from eosgg.models.detectors.roi_head import Detections
from eosgg.models.relation.objects import class_scores, greedy_class_nms, select_detections


def _detections(
    scores: list[float], labels: list[int], boxes: torch.Tensor | None = None
) -> Detections:
    n = len(scores)
    if boxes is None:
        boxes = torch.tensor([[10.0 * (i + 1), 20.0, 8.0, 4.0, 0.1] for i in range(n)])
        boxes = boxes.reshape(n, 5)
    order = torch.tensor(scores).argsort(descending=True)
    return Detections(
        boxes[order],
        torch.tensor(scores)[order],
        torch.tensor(labels)[order],
        torch.randn(n, 5)[order],
        torch.arange(n)[order],
    )


def test_selection_is_class_major_and_score_ordered() -> None:
    det = select_detections(_detections([0.9, 0.4, 0.8, 0.35, 0.1], [3, 1, 1, 3, 2]))
    assert det.labels.tolist() == [1, 1, 3, 3]
    assert det.scores.tolist() == pytest.approx([0.8, 0.4, 0.9, 0.35])


def test_threshold_drops_until_two_classes_are_detected() -> None:
    # One class above 0.3, a second only from 0.1: the 0.1 threshold is used.
    det = select_detections(_detections([0.9, 0.8, 0.15, 0.05], [2, 2, 4, 1]))
    assert sorted(det.labels.tolist()) == [2, 2, 4]
    # Never two classes: the last threshold keeps everything above it.
    one = select_detections(_detections([0.9, 0.0001], [2, 2]))
    assert one.labels.tolist() == [2, 2]
    assert len(select_detections(_detections([], []))) == 0
    with pytest.raises(ValueError, match="threshold"):
        select_detections(_detections([0.5], [1]), thresholds=())


def test_zero_coordinates_drop_only_in_the_first_column_holding_one() -> None:
    boxes = torch.tensor(
        [
            [10.0, 20.0, 0.0, 4.0, 0.1],  # zero width
            [30.0, 20.0, 8.0, 0.0, 0.1],  # zero height: kept, w is checked first
            [50.0, 20.0, 8.0, 4.0, 0.1],
        ]
    )
    det = select_detections(_detections([0.9, 0.8, 0.7], [1, 2, 3], boxes))
    assert det.boxes[:, 0].tolist() == [30.0, 50.0]


def test_greedy_class_nms_suppresses_later_boxes_only() -> None:
    boxes = torch.tensor([[10.0, 10.0, 8.0, 4.0, 0.0]] * 3)  # identical boxes
    logits = torch.tensor(
        [
            [0.0, 1.0, 3.0],  # P(class 2) = 0.84, the highest entry (first in row order)
            [0.0, 4.0, 3.5],
            [0.0, 1.0, 3.0],
        ]
    )
    labels = greedy_class_nms(logits, boxes, 0.5, background=-1.0, overwrite=True)
    # Box 0 takes class 2 and suppresses it on the later boxes 1 and 2; box 1 takes class 1
    # and suppresses it on box 2, which is left with zeros: the first column that is not the
    # background (-1) wins.
    assert labels.tolist() == [2, 1, 1]
    post = greedy_class_nms(logits, boxes, 0.5, background=0.0, overwrite=False)
    assert post.tolist() == [2, 1, 0]  # background 0 ties with the zeros and comes first


def test_greedy_class_nms_without_overlap_is_the_argmax() -> None:
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 5, generator=gen)
    boxes = torch.tensor([[50.0 * i, 0.0, 8.0, 4.0, 0.0] for i in range(6)])
    labels = greedy_class_nms(logits, boxes, 0.5, background=-1.0, overwrite=True)
    assert torch.equal(labels, logits[:, 1:].argmax(dim=1) + 1)
    assert greedy_class_nms(logits[:0], boxes[:0], 0.5, -1.0, True).shape == (0,)


def test_class_scores_ignore_the_background() -> None:
    logits = torch.tensor([[5.0, 0.0, 1.0], [0.0, 2.0, 0.0]])
    scores = class_scores(logits, torch.tensor([2, 0]))
    prob = torch.softmax(logits, dim=-1)
    torch.testing.assert_close(scores, torch.stack((prob[0, 2], torch.tensor(0.0))))
