"""Tests for the HBB detector heads, against the STAR toolkit's lib_mmdet fork.

The fixture is written by ``scripts/legacy/dump_hbb_fixtures.py components``.
"""

from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch

from eosgg.models.convert import convert_roi_head, convert_rpn_head
from eosgg.models.detectors.anchors import AnchorGenerator
from eosgg.models.detectors.coders import DeltaXYWHBBoxCoder
from eosgg.models.detectors.roi_head import (
    Detections,
    RoITestConfig,
    StandardRoIHead,
    multiclass_nms,
)
from eosgg.models.detectors.rpn import RPNHead, RPNTestConfig

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "hbb_detector_parity_v1.pt"
SAMPLE_STRIDE = 7919
HEIGHT, WIDTH = 160, 224


@cache
def load() -> dict[str, Any]:
    data: dict[str, Any] = torch.load(FIXTURE, weights_only=True)
    return data


def _state(component: str) -> dict[str, torch.Tensor]:
    raw: dict[str, torch.Tensor] = load()[f"{component}/state_dict"]
    return {k: v.float() if v.is_floating_point() else v for k, v in raw.items()}


def _pyramid() -> list[torch.Tensor]:
    return [load()[f"pyramid{i}"].float() for i in range(5)]


def _assert_matches(actual: torch.Tensor, key: str, atol: float, rtol: float = 1e-4) -> None:
    data = load()
    if key in data:
        torch.testing.assert_close(actual, data[key], atol=atol, rtol=rtol)
        return
    shape = tuple(data[f"{key}/shape"].tolist())
    assert tuple(actual.shape) == shape, (tuple(actual.shape), shape)
    expected = data[f"{key}/values"]
    index = (torch.arange(len(expected), dtype=torch.int64) * SAMPLE_STRIDE) % actual.numel()
    torch.testing.assert_close(actual.flatten()[index], expected, atol=atol, rtol=rtol)


def _rpn() -> RPNHead:
    cfg = load()["meta/configs"]["rpn"]
    anchors = cfg["anchor_generator"]
    head = RPNHead(
        cfg["in_channels"],
        cfg["feat_channels"],
        AnchorGenerator(
            strides=tuple(anchors["strides"]),
            ratios=tuple(anchors["ratios"]),
            scales=tuple(anchors["scales"]),
        ),
    )
    head.load_state_dict(convert_rpn_head(_state("rpn")))
    return head.eval()


def _rpn_config() -> RPNTestConfig:
    cfg = load()["meta/configs"]["rpn"]["test_cfg"]
    return RPNTestConfig(
        nms_pre=cfg["nms_pre"],
        max_per_img=cfg["max_per_img"],
        iou_threshold=cfg["nms"]["iou_threshold"],
        min_box_size=cfg["min_bbox_size"],
    )


def _roi() -> StandardRoIHead:
    cfg = load()["meta/configs"]["roi"]
    head = StandardRoIHead(
        cfg["bbox_head"]["in_channels"],
        cfg["bbox_head"]["num_classes"],
        cfg["bbox_head"]["fc_out_channels"],
        finest_scale=cfg["bbox_roi_extractor"]["finest_scale"],
    )
    head.load_state_dict(convert_roi_head(_state("roi")))
    return head.eval()


def _roi_config() -> RoITestConfig:
    cfg = load()["meta/configs"]["roi"]["test_cfg"]
    return RoITestConfig(cfg["score_thr"], cfg["nms"]["iou_threshold"], cfg["max_per_img"])


def _class_major(det: Detections) -> torch.Tensor:
    """Order of the detections grouped by class (legacy per-class lists), score order inside."""
    return det.labels.argsort(stable=True)


def test_coder_decode_matches_mmdet() -> None:
    data = load()
    rpn = DeltaXYWHBBoxCoder()
    roi = DeltaXYWHBBoxCoder(stds=(0.1, 0.1, 0.2, 0.2))
    rois, deltas = data["coder/rois"], data["coder/deltas"]
    # float32 exp() rounds differently across CPU vector paths: about 1e-5 relative (seen on
    # the CI runners), so allow a few ulps of the box size.
    atol, rtol = 1e-4, 3e-5
    torch.testing.assert_close(
        rpn.decode(rois, deltas, (300, 400)), data["coder/rpn"], atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        rpn.decode(rois, deltas), data["coder/rpn_unclipped"], atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        roi.decode(rois, data["coder/per_class_deltas"], (300, 400)),
        data["coder/roi_per_class"],
        atol=atol,
        rtol=rtol,
    )


def test_coder_round_trip() -> None:
    coder = DeltaXYWHBBoxCoder(stds=(0.1, 0.1, 0.2, 0.2))
    rois = load()["coder/rois"][:50]
    boxes = rois + torch.tensor([3.0, -2.0, 5.0, 4.0])
    torch.testing.assert_close(coder.decode(rois, coder.encode(rois, boxes)), boxes)


def test_rpn_proposals_match_mmdet() -> None:
    with torch.no_grad():
        proposals = _rpn().predict(_pyramid(), _rpn_config(), (HEIGHT, WIDTH))
    for i, ours in enumerate(proposals):
        torch.testing.assert_close(ours, load()[f"rpn/proposals{i}"], atol=1e-4, rtol=1e-5)


def test_rpn_drops_empty_proposals() -> None:
    head = _rpn()
    assert head.rpn_reg.bias is not None
    with torch.no_grad():
        head.rpn_reg.bias.fill_(-50.0)  # every proposal collapses to zero width and height
        proposals = head.predict(_pyramid(), _rpn_config(), (HEIGHT, WIDTH))
    assert all(p.shape == (0, 5) for p in proposals)


def test_roi_forward_matches_mmdet() -> None:
    data = load()
    head = _roi()
    with torch.no_grad():
        pooled = head.extractor(_pyramid(), data["roi/rois"])
        shared = head.bbox_head.shared(pooled)
        logits, deltas = head(_pyramid(), data["roi/rois"])
    _assert_matches(pooled, "roi/pooled", atol=1e-5)
    _assert_matches(shared, "roi/shared", atol=1e-4)
    # eosgg puts the background first, mmdet last.
    cls_score = logits.roll(-1, dims=1)
    _assert_matches(cls_score, "roi/cls_score", atol=1e-4)
    _assert_matches(deltas, "roi/bbox_pred", atol=1e-4)


def test_roi_detections_match_lib_mmdet() -> None:
    data = load()
    proposals = [data[f"rpn/proposals{i}"] for i in range(2)]
    detections = _roi().predict(_pyramid(), proposals, [(HEIGHT, WIDTH)] * 2, _roi_config())
    for i, det in enumerate(detections):
        order = _class_major(det)
        assert det.boxes_per_class is not None
        assert len(det) == len(data[f"roi/dets{i}"])
        torch.testing.assert_close(det.labels[order], data[f"roi/labels{i}"] + 1)
        torch.testing.assert_close(det.boxes[order], data[f"roi/dets{i}"][:, :4], atol=1e-3, rtol=0)
        torch.testing.assert_close(det.scores[order], data[f"roi/dets{i}"][:, 4], atol=1e-5, rtol=0)
        torch.testing.assert_close(
            det.class_logits[order].roll(-1, dims=1), data[f"roi/logits{i}"], atol=1e-4, rtol=0
        )
        torch.testing.assert_close(
            det.boxes_per_class[order], data[f"roi/boxes_per_class{i}"], atol=1e-3, rtol=0
        )


def test_boxes_per_class_hold_each_label_box() -> None:
    data = load()
    proposals = [data["rpn/proposals0"]]
    pyramid = [p[:1] for p in _pyramid()]
    det = _roi().predict(pyramid, proposals, [(HEIGHT, WIDTH)])[0]
    assert det.boxes_per_class is not None
    picked = det.boxes_per_class[torch.arange(len(det)), det.labels]
    torch.testing.assert_close(picked, det.boxes)
    torch.testing.assert_close(det.boxes_per_class[:, 0], det.boxes_per_class[:, 1])


@pytest.mark.parametrize("case", ["small", "split"])
def test_multiclass_nms_matches_lib_mmdet(case: str) -> None:
    data = load()
    boxes = data[f"nms/{case}/boxes"].float()
    scores = data[f"nms/{case}/scores"].float()
    num = boxes.shape[0]
    kept, kept_scores, labels, index, per_class = multiclass_nms(
        boxes.reshape(num, -1),
        scores.roll(1, dims=1),  # background first
        float(data[f"nms/{case}/score_thr"]),
        0.5,
        100,
    )
    expected = data[f"nms/{case}/dets"]
    torch.testing.assert_close(index, data[f"nms/{case}/select"])
    torch.testing.assert_close(labels, data[f"nms/{case}/labels"] + 1)
    torch.testing.assert_close(kept, expected[:, :4])
    torch.testing.assert_close(kept_scores, expected[:, 4])
    torch.testing.assert_close(per_class, torch.cat([boxes[:, :1], boxes], dim=1)[index])


def test_detections_index_and_cat_carry_boxes_per_class() -> None:
    det = Detections(
        torch.zeros(3, 4),
        torch.ones(3),
        torch.ones(3, dtype=torch.long),
        torch.zeros(3, 49),
        torch.arange(3),
        torch.arange(3 * 49 * 4, dtype=torch.float32).reshape(3, 49, 4),
    )
    assert det.boxes_per_class is not None
    joined = Detections.cat([det.index(torch.tensor([2])), det.index(torch.tensor([0]))])
    assert joined.boxes_per_class is not None
    torch.testing.assert_close(joined.boxes_per_class, det.boxes_per_class[[2, 0]])
    plain = Detections(det.boxes, det.scores, det.labels, det.class_logits, det.proposal_index)
    with pytest.raises(ValueError, match="boxes_per_class"):
        Detections.cat([det, plain])
