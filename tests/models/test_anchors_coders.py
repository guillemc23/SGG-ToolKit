"""Tests for the anchor generator and box coders, against mmdet / mmrotate."""

import pytest
import torch
from tests.models import detector_fixture as fx

from eosgg.models.detectors.anchors import AnchorGenerator
from eosgg.models.detectors.coders import DeltaXYWHACoder, MidpointOffsetCoder
from eosgg.ops.rotated import box_iou_rotated


def test_anchors_match_mmdet() -> None:
    cfg = fx.config("rpn")["anchor_generator"]
    generator = AnchorGenerator(cfg["strides"], cfg["ratios"], cfg["scales"])
    sizes = [(64, 72), (32, 36), (16, 18), (8, 9), (4, 5)]
    for i, anchors in enumerate(generator.grid_anchors(sizes)):
        fx.assert_matches(anchors, f"rpn/anchors{i}", atol=0, rtol=0)


def test_anchors_reject_wrong_level_count() -> None:
    with pytest.raises(ValueError, match="expected 5 feature sizes"):
        AnchorGenerator().grid_anchors([(4, 4)])


def test_midpoint_offset_coder_matches_mmrotate() -> None:
    data = fx.load()
    coder = MidpointOffsetCoder()
    encoded = coder.encode(data["coder/anchors"], data["coder/boxes"])
    torch.testing.assert_close(encoded, data["coder/midpoint/encoded"], atol=1e-4, rtol=1e-4)
    decoded = coder.decode(data["coder/anchors"], data["coder/midpoint/deltas"])
    torch.testing.assert_close(decoded, data["coder/midpoint/decoded"], atol=1e-3, rtol=1e-4)


def test_delta_xywha_coder_matches_mmrotate() -> None:
    data = fx.load()
    coder = DeltaXYWHACoder()
    encoded = coder.encode(data["coder/proposals"], data["coder/boxes"])
    torch.testing.assert_close(encoded, data["coder/xywha/encoded"], atol=1e-4, rtol=1e-4)
    decoded = coder.decode(data["coder/proposals"], data["coder/xywha/deltas"])
    torch.testing.assert_close(decoded, data["coder/xywha/decoded"], atol=1e-3, rtol=1e-4)
    clamped = coder.decode(data["coder/proposals"], data["coder/xywha/deltas"], (300, 400))
    torch.testing.assert_close(clamped, data["coder/xywha/decoded_clamped"], atol=1e-3, rtol=1e-4)


def _random_boxes(n: int, gen: torch.Generator) -> torch.Tensor:
    """Oriented boxes whose angles stay at least 0.1 rad away from the axes."""
    sign = torch.randint(0, 2, (n, 1), generator=gen) * 2 - 1
    angle = sign * (0.1 + torch.rand(n, 1, generator=gen) * 1.3)
    return torch.cat(
        [
            torch.rand(n, 2, generator=gen) * 300,
            torch.rand(n, 1, generator=gen) * 60 + 40,
            torch.rand(n, 1, generator=gen) * 30 + 5,
            angle,
        ],
        dim=1,
    )


def test_coders_round_trip() -> None:
    gen = torch.Generator().manual_seed(0)
    boxes = _random_boxes(200, gen)
    anchors = torch.cat([boxes[:, :2] - 30, boxes[:, :2] + 30], dim=1)
    midpoint = MidpointOffsetCoder()
    decoded = midpoint.decode(anchors, midpoint.encode(anchors, boxes))
    assert box_iou_rotated(decoded, boxes, aligned=True).min().item() > 0.999
    xywha = DeltaXYWHACoder()
    proposals = boxes.roll(1, dims=0)
    decoded = xywha.decode(proposals, xywha.encode(proposals, boxes))
    torch.testing.assert_close(decoded, boxes, atol=1e-3, rtol=1e-4)


def test_midpoint_offset_coder_is_ambiguous_near_the_axes() -> None:
    # Like mmrotate: the top corners differ by more than 0.1 px but the right ones do not, so
    # the encoding mixes the top-left and bottom-right corners and decodes to a flat box.
    box = torch.tensor([[125.3, 81.3, 67.8, 20.7, 0.00226]])
    anchor = torch.tensor([[95.3, 51.3, 155.3, 111.3]])
    coder = MidpointOffsetCoder()
    decoded = coder.decode(anchor, coder.encode(anchor, box))
    assert decoded[0, 3].item() < 0.1
