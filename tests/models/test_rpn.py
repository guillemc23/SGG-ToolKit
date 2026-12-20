"""Tests for the oriented RPN head, against mmrotate's OrientedRPNHead."""

import pytest
import torch
from tests.models import detector_fixture as fx

from eosgg.models.convert import convert_rpn_head
from eosgg.models.detectors.rpn import OrientedRPNHead, RPNTestConfig
from eosgg.ops.rotated import box_iou_rotated


def test_head_outputs_match_mmrotate() -> None:
    head = fx.tiny_rpn()
    with torch.no_grad():
        logits, deltas = head(fx.pyramid())
    for i, (logit, delta) in enumerate(zip(logits, deltas, strict=True)):
        fx.assert_matches(logit, f"rpn/cls{i}", atol=1e-4)
        fx.assert_matches(delta, f"rpn/reg{i}", atol=1e-4)


def test_proposals_match_mmrotate() -> None:
    proposals = fx.proposals()
    data = fx.load()
    for i, ours in enumerate(proposals):
        expected = data[f"rpn/proposals{i}"]
        assert ours.shape == expected.shape
        # Same proposals in the same order; boxes to 1e-3 px (float32 decoding).
        torch.testing.assert_close(ours[:, 5], expected[:, 5], atol=1e-5, rtol=0)
        ious = box_iou_rotated(ours[:, :5], expected[:, :5], aligned=True)
        assert ious.min().item() > 0.9999
        torch.testing.assert_close(ours[:, :4], expected[:, :4], atol=1e-3, rtol=1e-5)


def test_min_box_size_and_empty_output() -> None:
    head = OrientedRPNHead(in_channels=4, feat_channels=4).eval()
    features = [torch.randn(1, 4, 8 // 2**i + 1, 8 // 2**i + 1) for i in range(5)]
    proposals = head.predict(features, RPNTestConfig(min_box_size=1e9))
    assert proposals[0].shape == (0, 6)
    capped = head.predict(features, RPNTestConfig(max_per_img=7))
    assert capped[0].shape == (7, 6)
    assert bool((capped[0][:-1, 5] >= capped[0][1:, 5]).all())


def test_converter_rejects_unknown_keys() -> None:
    with pytest.raises(KeyError, match="unexpected RPN head key"):
        convert_rpn_head({"rpn_extra.weight": torch.zeros(1)})
