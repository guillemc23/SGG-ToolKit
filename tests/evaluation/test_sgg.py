"""Unit tests of the STAR scene graph metrics on hand-made scene graphs."""

import math

import pytest
import torch

from eosgg.evaluation.sgg import (
    SceneGraphEvaluator,
    harmonic_mean,
    match_relations,
)

# Three well separated horizontal boxes; box 3 duplicates box 0.
HBB = torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0], [100.0, 0.0, 110.0, 10.0]])


def test_ranks_follow_the_first_matching_prediction() -> None:
    labels = torch.tensor([1, 2, 3])
    gt_relations = torch.tensor([[0, 1, 4], [0, 1, 5], [1, 2, 4], [2, 0, 6]])
    pairs = torch.tensor([[1, 2], [0, 1], [2, 0], [0, 1]])
    predicates = torch.tensor([7, 5, 6, 4])
    ranks = match_relations(HBB, labels, gt_relations, HBB, labels, pairs, predicates)
    # (0, 1, 4) at rank 3, (0, 1, 5) at 1, (1, 2, 4) never (predicted 7), (2, 0, 6) at 2.
    assert ranks.tolist() == [3, 1, -1, 2]
    assert match_relations(
        HBB, labels, gt_relations, HBB, labels, pairs, predicates, top=2
    ).tolist() == [
        -1,
        1,
        -1,
        -1,
    ]


def test_classes_and_boxes_must_both_match() -> None:
    gt_labels = torch.tensor([1, 2, 3])
    gt_relations = torch.tensor([[0, 1, 4]])
    pairs, predicates = torch.tensor([[0, 1]]), torch.tensor([4])
    wrong_class = torch.tensor([1, 3, 3])
    assert (
        match_relations(HBB, gt_labels, gt_relations, HBB, wrong_class, pairs, predicates).item()
        == -1
    )
    moved = HBB.clone()
    moved[1] += 6.0  # IoU 16 / 184 with the ground truth
    assert (
        match_relations(HBB, gt_labels, gt_relations, moved, gt_labels, pairs, predicates).item()
        == -1
    )
    shifted = HBB.clone()
    shifted[1] += torch.tensor([2.0, 0.0, 2.0, 0.0])  # IoU 80 / 120
    assert (
        match_relations(HBB, gt_labels, gt_relations, shifted, gt_labels, pairs, predicates).item()
        == 0
    )


def test_oriented_boxes_use_rotated_iou() -> None:
    gt = torch.tensor([[0.0, 0.0, 20.0, 4.0, 0.0], [50.0, 0.0, 10.0, 10.0, 0.0]])
    labels = torch.tensor([1, 2])
    gt_relations = torch.tensor([[0, 1, 1]])
    pairs, predicates = torch.tensor([[0, 1]]), torch.tensor([1])
    turned = gt.clone()
    turned[0, 4] = math.pi / 2  # a cross: IoU 16 / 144
    assert match_relations(gt, labels, gt_relations, turned, labels, pairs, predicates).item() == -1
    assert match_relations(gt, labels, gt_relations, gt, labels, pairs, predicates).item() == 0


def test_legacy_pixel_offset_changes_small_box_matches() -> None:
    gt = torch.tensor([[0.0, 0.0, 2.0, 2.0], [20.0, 20.0, 30.0, 30.0]])
    shifted = torch.tensor([[1.0, 0.0, 3.0, 2.0], [20.0, 20.0, 30.0, 30.0]])
    labels = torch.tensor([1, 2])
    args = (
        gt,
        labels,
        torch.tensor([[0, 1, 1]]),
        shifted,
        labels,
        torch.tensor([[0, 1]]),
        torch.tensor([1]),
    )
    # Continuous IoU 2 / 6; with x2 - x1 + 1 widths 6 / 12, exactly the threshold.
    assert match_relations(*args).item() == -1
    assert match_relations(*args, pixel_offset=1.0).item() == 0


def test_box_formats_must_agree() -> None:
    labels = torch.tensor([1, 2, 3])
    obb = torch.zeros(3, 5)
    with pytest.raises(ValueError, match="like gt_boxes"):
        match_relations(
            HBB,
            labels,
            torch.tensor([[0, 1, 1]]),
            obb,
            labels,
            torch.tensor([[0, 1]]),
            torch.tensor([1]),
        )


def test_recall_divides_by_distinct_pairs() -> None:
    """Two predicates on one pair, both recalled by two overlapping detections: MR counts 2/1."""
    gt_labels = torch.tensor([1, 2])
    gt_relations = torch.tensor([[0, 1, 1], [0, 1, 2]])
    boxes = torch.cat((HBB[:2], HBB[:1]))
    labels = torch.tensor([1, 2, 1])
    pairs, predicates = torch.tensor([[0, 1], [2, 1]]), torch.tensor([1, 2])
    evaluator = SceneGraphEvaluator(num_predicates=3, ks=(1, 2))
    matches = evaluator.update(boxes, labels, pairs, predicates, HBB[:2], gt_labels, gt_relations)
    assert matches is not None and matches.num_pairs == 1
    metrics = evaluator.compute()
    assert metrics.recall == {1: 1.0, 2: 2.0}
    # Per predicate: 1 -> 1/1 at both K, 2 -> 0 then 1, 3 never occurs (0).
    assert metrics.predicate_recall == {1: [1.0, 0.0, 0.0], 2: [1.0, 1.0, 0.0]}
    assert metrics.mean_recall == pytest.approx({1: 1 / 3, 2: 2 / 3})


def test_images_without_relations_or_pairs_are_skipped() -> None:
    evaluator = SceneGraphEvaluator(num_predicates=2, ks=(10,))
    labels = torch.tensor([1, 2, 3])
    none = torch.zeros((0, 3), dtype=torch.int64)
    pairs, predicates = torch.tensor([[0, 1]]), torch.tensor([1])
    assert evaluator.update(HBB, labels, pairs, predicates, HBB, labels, none) is None
    no_pairs = torch.zeros((0, 2), dtype=torch.int64)
    gt_relations = torch.tensor([[0, 1, 1]])
    assert (
        evaluator.update(HBB, labels, no_pairs, predicates[:0], HBB, labels, gt_relations) is None
    )
    assert evaluator.compute().num_images == 0
    assert evaluator.update(HBB, labels, pairs, predicates, HBB, labels, gt_relations) is not None
    metrics = evaluator.compute()
    assert (metrics.num_images, metrics.num_skipped) == (1, 2)
    assert metrics.recall == {10: 1.0}
    assert metrics.mean_recall == {10: 0.5}


def test_mean_recall_averages_each_predicate_over_its_images() -> None:
    evaluator = SceneGraphEvaluator(num_predicates=2, ks=(5,))
    labels = torch.tensor([1, 2, 3])
    # Image 1: predicate 1 recalled; image 2: predicate 1 missed, predicate 2 recalled.
    evaluator.update(
        HBB,
        labels,
        torch.tensor([[0, 1]]),
        torch.tensor([1]),
        HBB,
        labels,
        torch.tensor([[0, 1, 1]]),
    )
    evaluator.update(
        HBB,
        labels,
        torch.tensor([[1, 2]]),
        torch.tensor([2]),
        HBB,
        labels,
        torch.tensor([[0, 1, 1], [1, 2, 2]]),
    )
    metrics = evaluator.compute()
    assert metrics.predicate_recall[5] == [0.5, 1.0]
    assert metrics.mean_recall[5] == 0.75
    assert metrics.recall[5] == pytest.approx((1.0 + 0.5) / 2)
    assert metrics.harmonic_recall[5] == pytest.approx(harmonic_mean(0.75, 0.75))


def test_harmonic_mean_matches_the_paper() -> None:
    # OBB RPCM PredCls on STAR test, K = 1500: MR 64.23, mMR 41.24, HMR 50.23.
    assert harmonic_mean(64.23, 41.24) == pytest.approx(50.23, abs=5e-3)
    assert harmonic_mean(0.0, 0.0) == 0.0


def test_empty_evaluator_and_summary() -> None:
    evaluator = SceneGraphEvaluator(num_predicates=2, ks=(2000, 1500, 1500))
    assert evaluator.ks == (1500, 2000)
    metrics = evaluator.compute()
    assert metrics.recall == {1500: 0.0, 2000: 0.0}
    text = metrics.summary()
    assert "MR" in text and "HMR" in text and "0 images, 0 skipped" in text
    with pytest.raises(ValueError, match="positive"):
        SceneGraphEvaluator(num_predicates=2, ks=(0,))
