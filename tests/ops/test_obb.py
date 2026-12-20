import math
from collections.abc import Callable

import pytest
import torch

from eosgg.ops.obb import (
    hbb2obb,
    norm_angle_le90,
    obb2corners,
    obb2hbb,
    obb2poly,
    poly2obb,
    regularize_obb,
)


def _random_le90(n: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    centre = torch.rand(n, 2, generator=gen, dtype=torch.float64) * 100
    sides = torch.rand(n, 2, generator=gen, dtype=torch.float64) * 50 + 1
    w = sides.max(dim=1).values
    h = sides.min(dim=1).values
    angle = (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * math.pi * 0.999
    return torch.stack((centre[:, 0], centre[:, 1], w, h, angle), dim=1)


def test_norm_angle_le90_range() -> None:
    angles = torch.linspace(-10, 10, 1001, dtype=torch.float64)
    wrapped = norm_angle_le90(angles)
    assert torch.all(wrapped >= -math.pi / 2)
    assert torch.all(wrapped < math.pi / 2)
    # Same orientation modulo pi.
    torch.testing.assert_close(torch.sin(2 * wrapped), torch.sin(2 * angles))


def test_axis_aligned_corners() -> None:
    boxes = torch.tensor([[10.0, 20.0, 8.0, 4.0, 0.0]])
    corners = obb2corners(boxes)
    expected = torch.tensor([[[6.0, 18.0], [14.0, 18.0], [14.0, 22.0], [6.0, 22.0]]])
    torch.testing.assert_close(corners, expected)


def test_rotation_sense_matches_mmrotate() -> None:
    # A quarter turn maps the box's width axis onto +y (down in image coordinates).
    boxes = torch.tensor([[0.0, 0.0, 2.0, 0.0, math.pi / 2]], dtype=torch.float64)
    corners = obb2corners(boxes)
    torch.testing.assert_close(corners[0, 1], torch.tensor([0.0, 1.0], dtype=torch.float64))


def test_poly_round_trip() -> None:
    boxes = _random_le90(200)
    torch.testing.assert_close(poly2obb(obb2poly(boxes)), boxes)


def test_regularize_obb_swaps_tall_boxes() -> None:
    boxes = torch.tensor([[5.0, 5.0, 2.0, 6.0, 0.1]], dtype=torch.float64)
    reg = regularize_obb(boxes)
    assert reg[0, 2] == 6.0 and reg[0, 3] == 2.0
    torch.testing.assert_close(
        reg[0, 4], torch.tensor(0.1 + math.pi / 2 - math.pi, dtype=torch.float64)
    )
    # Same rectangle: corner sets match up to ordering.
    a = obb2corners(boxes)[0]
    b = obb2corners(reg)[0]
    dists = torch.cdist(a, b)
    assert torch.all(dists.min(dim=1).values < 1e-9)


def test_obb2hbb_encloses_corners() -> None:
    boxes = _random_le90(100, seed=1)
    corners = obb2corners(boxes)
    hbb = obb2hbb(boxes)
    torch.testing.assert_close(hbb[:, 0], corners[..., 0].min(dim=1).values)
    torch.testing.assert_close(hbb[:, 1], corners[..., 1].min(dim=1).values)
    torch.testing.assert_close(hbb[:, 2], corners[..., 0].max(dim=1).values)
    torch.testing.assert_close(hbb[:, 3], corners[..., 1].max(dim=1).values)


def test_hbb2obb_round_trip() -> None:
    hbb = torch.tensor([[0.0, 0.0, 10.0, 4.0], [2.0, 3.0, 6.0, 15.0]], dtype=torch.float64)
    obb = hbb2obb(hbb)
    assert torch.all(obb[:, 2] >= obb[:, 3])
    torch.testing.assert_close(obb2hbb(obb), hbb)


@pytest.mark.parametrize(
    ("fn", "shape"),
    [(obb2corners, (3, 4)), (poly2obb, (3, 5)), (hbb2obb, (3, 5)), (regularize_obb, (3,))],
)
def test_bad_shapes_raise(
    fn: Callable[[torch.Tensor], torch.Tensor], shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="must have shape"):
        fn(torch.zeros(shape))
