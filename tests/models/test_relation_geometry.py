"""Tests for the relation head geometry, against the legacy relation head."""

import math

import pytest
import torch
from tests.models import relation_fixture as fx

from eosgg.models.relation.geometry import (
    box_info,
    layout_masks,
    legacy_corners,
    obb_info,
    pair_info,
    union_boxes,
)
from eosgg.ops.obb import obb2corners


@fx.needs_fixture
@pytest.mark.parametrize("mode", fx.MODES)
def test_union_boxes_match_legacy(mode: str) -> None:
    pairs = fx.record(mode, "pairs_final")
    boxes = fx.boxes()
    union = union_boxes(boxes[pairs[:, 0]], boxes[pairs[:, 1]])
    expected = fx.record(mode, "union_boxes")
    torch.testing.assert_close(union[:, :4], expected[:, :4], atol=1e-4, rtol=1e-5)
    angle = torch.remainder(union[:, 4] - expected[:, 4] + math.pi / 2, math.pi) - math.pi / 2
    assert angle.abs().max() < 1e-5


@fx.needs_fixture
@pytest.mark.parametrize("mode", fx.MODES)
def test_layout_masks_match_legacy(mode: str) -> None:
    pairs = fx.record(mode, "pairs_final")
    boxes = fx.boxes()
    masks = layout_masks(boxes[pairs[:, 0]], boxes[pairs[:, 1]], fx.image_size())
    assert torch.equal(masks[:, 0], fx.record(mode, "rect_head").float())
    assert torch.equal(masks[:, 1], fx.record(mode, "rect_tail").float())


def test_obb_info_values() -> None:
    boxes = torch.tensor([[50.0, 20.0, 30.0, 10.0, 0.25]])
    info = obb_info(boxes, (100, 40))
    expected = torch.tensor(
        [[0.3, 0.25, 0.5, 0.5, 3.0, 0.25, math.hypot(30, 10) / math.hypot(100, 40), 0.075, 2.5]]
    )
    torch.testing.assert_close(info, expected)


def test_box_info_normalises_by_the_long_side_at_least_100() -> None:
    boxes = torch.tensor([[10.0, 5.0, 8.0, 4.0, 0.0]])
    torch.testing.assert_close(
        box_info(boxes, (50, 20)), torch.tensor([[6.0, 3.0, 14.0, 7.0, 10.0, 5.0, 8.0, 4.0]]) / 100
    )
    torch.testing.assert_close(box_info(boxes, (400, 20)) * 400, box_info(boxes, (50, 20)) * 100)


def test_pair_info_union_and_empty_intersection() -> None:
    head = torch.tensor([[0.0, 0.0, 0.2, 0.2, 0.1, 0.1, 0.2, 0.2]])
    tail = torch.tensor([[0.5, 0.5, 0.6, 0.6, 0.55, 0.55, 0.1, 0.1]])
    info = pair_info(head, tail)
    assert info.shape == (1, 32)
    # Legacy quirk: the union's sides get + 1 even on normalised coordinates.
    torch.testing.assert_close(
        info[0, 16:24], torch.tensor([0.0, 0.0, 0.6, 0.6, 0.8, 0.8, 1.6, 1.6])
    )
    assert (info[0, 24:] == 0).all()


def test_legacy_corners_match_obb2corners() -> None:
    gen = torch.Generator().manual_seed(0)
    boxes = torch.rand(50, 5, generator=gen, dtype=torch.float64) * torch.tensor(
        [100, 100, 30, 10, 3]
    )
    torch.testing.assert_close(legacy_corners(boxes), obb2corners(boxes))


def test_layout_masks_shape_and_order() -> None:
    head = torch.tensor([[20.0, 20.0, 30.0, 10.0, 0.0]])
    tail = torch.tensor([[80.0, 80.0, 20.0, 20.0, 0.0]])
    masks = layout_masks(head, tail, (100, 100))
    assert masks.shape == (1, 2, 27, 27)
    assert masks[0, 0, 5, 5] == 1 and masks[0, 0, 21, 21] == 0
    assert masks[0, 1, 21, 21] == 1 and masks[0, 1, 5, 5] == 0
