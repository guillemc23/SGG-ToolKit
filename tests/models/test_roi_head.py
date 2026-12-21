"""Tests for the oriented RoI head, against mmrotate's OrientedStandardRoIHead."""

import pytest
import torch
from tests.models import detector_fixture as fx

from eosgg.models.convert import convert_roi_head
from eosgg.models.detectors.roi_head import (
    Detections,
    RotatedRoIExtractor,
    multiclass_nms_rotated,
)
from eosgg.ops.rotated import box_iou_rotated


def test_forward_matches_mmrotate() -> None:
    data = fx.load()
    head = fx.tiny_roi_head()
    rois = data["roi/rois"]
    with torch.no_grad():
        features = head.extractor(fx.pyramid(), rois)
        logits, deltas = head.bbox_head(features)
    fx.assert_matches(features, "roi/bbox_feats", atol=1e-4)
    # eosgg puts the background first, mmdet last.
    torch.testing.assert_close(logits, data["roi/cls_score"].roll(1, dims=1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(deltas, data["roi/bbox_pred"], atol=1e-4, rtol=1e-4)


def test_shared_features_feed_both_branches() -> None:
    head = fx.tiny_roi_head()
    features = torch.randn(3, 16, 7, 7)
    with torch.no_grad():
        shared = head.bbox_head.shared(features)
        logits, deltas = head.bbox_head(features)
    assert (shared >= 0).all()
    torch.testing.assert_close(logits, head.bbox_head.fc_cls(shared))
    torch.testing.assert_close(deltas, head.bbox_head.fc_reg(shared))


def test_detections_match_mmrotate() -> None:
    data = fx.load()
    head = fx.tiny_roi_head()
    detections = head.predict(fx.pyramid(), fx.proposals(), [(256, 288)] * 2, fx.roi_test_config())
    for i, det in enumerate(detections):
        expected = data[f"roi/dets{i}"]
        assert len(det) == len(expected)
        torch.testing.assert_close(det.scores, expected[:, 5], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(det.labels, data[f"roi/labels{i}"] + 1)
        ious = box_iou_rotated(det.boxes, expected[:, :5], aligned=True)
        assert ious.min().item() > 0.999
        torch.testing.assert_close(det.boxes[:, :4], expected[:, :4], atol=2e-3, rtol=1e-5)


def test_detections_carry_their_proposal() -> None:
    head = fx.tiny_roi_head()
    proposals = fx.proposals()
    det = head.predict(fx.pyramid(), proposals, [(256, 288)] * 2, fx.roi_test_config())[0]
    assert det.class_logits.shape == (len(det), head.num_classes + 1)
    rois = torch.cat([torch.zeros(len(proposals[0]), 1), proposals[0][:, :5]], dim=1)
    with torch.no_grad():
        logits, _ = head(fx.pyramid(), rois)
    torch.testing.assert_close(det.class_logits, logits[det.proposal_index])
    picked = det.class_logits.softmax(-1).gather(1, det.labels[:, None]).squeeze(1)
    torch.testing.assert_close(picked, det.scores)


def test_extractor_levels() -> None:
    extractor = RotatedRoIExtractor(finest_scale=16)
    sides = torch.tensor([8.0, 31.9, 32.0, 64.0, 128.0, 1000.0])
    rois = torch.stack(
        [torch.zeros(6), torch.zeros(6), torch.zeros(6), sides, sides, torch.zeros(6)], 1
    )
    assert extractor.levels(rois).tolist() == [0, 0, 1, 2, 3, 3]


def test_multiclass_nms_without_candidates() -> None:
    boxes = torch.tensor([[10.0, 10.0, 5.0, 3.0, 0.0]])
    scores = torch.tensor([[0.97, 0.01, 0.02]])
    kept, kept_scores, labels, index = multiclass_nms_rotated(boxes, scores, 0.05, 0.1)
    assert kept.shape == (0, 5) and kept_scores.shape == (0,) and labels.shape == (0,)
    assert index.shape == (0,)


def test_multiclass_nms_keeps_classes_apart() -> None:
    boxes = torch.tensor([[10.0, 10.0, 5.0, 3.0, 0.0], [10.5, 10.0, 5.0, 3.0, 0.0]])
    scores = torch.tensor([[0.1, 0.6, 0.3], [0.1, 0.5, 0.4]])
    _, kept_scores, labels, index = multiclass_nms_rotated(boxes, scores, 0.05, 0.1)
    assert labels.tolist() == [1, 2]
    assert index.tolist() == [0, 1]
    assert kept_scores.tolist() == pytest.approx([0.6, 0.4])


def test_detections_index_and_cat() -> None:
    det = Detections(
        torch.zeros(3, 5),
        torch.tensor([0.9, 0.5, 0.2]),
        torch.tensor([1, 2, 3]),
        torch.zeros(3, 4),
        torch.tensor([4, 5, 6]),
    )
    part = det.index(torch.tensor([True, False, True]))
    assert part.labels.tolist() == [1, 3]
    assert len(Detections.cat([part, det])) == 5


def test_converter_class_order() -> None:
    state = {
        "bbox_head.fc_cls.weight": torch.arange(4.0)[:, None],
        "bbox_head.fc_cls.bias": torch.arange(4.0),
        "bbox_head.fc_reg.weight": torch.zeros(5, 1),
    }
    assert convert_roi_head(state)["bbox_head.fc_cls.bias"].tolist() == [3, 0, 1, 2]
    reordered = convert_roi_head(state, class_order=[2, 0, 1])
    assert reordered["bbox_head.fc_cls.bias"].tolist() == [3, 2, 0, 1]
    with pytest.raises(ValueError, match="permutation"):
        convert_roi_head(state, class_order=[0, 0, 1])
    with pytest.raises(KeyError, match="unexpected RoI head key"):
        convert_roi_head({**state, "bbox_head.shared_convs.0.weight": torch.zeros(1)})
