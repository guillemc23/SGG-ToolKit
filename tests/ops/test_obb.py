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
    poly2obb_min_area,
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
    [
        (obb2corners, (3, 4)),
        (poly2obb, (3, 5)),
        (hbb2obb, (3, 5)),
        (regularize_obb, (3,)),
    ],
)
def test_bad_shapes_raise(
    fn: Callable[[torch.Tensor], torch.Tensor], shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="must have shape"):
        fn(torch.zeros(shape))


def _poly_area(polys: torch.Tensor) -> torch.Tensor:
    x, y = polys.unflatten(-1, (4, 2)).unbind(-1)
    area: torch.Tensor = 0.5 * (x * torch.roll(y, -1, -1) - torch.roll(x, -1, -1) * y).sum(-1).abs()
    return area


def test_poly2obb_min_area_exact_on_rectangles() -> None:
    boxes = _random_le90(200)
    fitted = poly2obb_min_area(obb2poly(boxes))
    torch.testing.assert_close(fitted[:, :4], boxes[:, :4])
    diff = torch.remainder(fitted[:, 4] - boxes[:, 4] + math.pi / 2, math.pi) - math.pi / 2
    assert diff.abs().max() < 1e-9


def test_poly2obb_min_area_ignores_corner_order() -> None:
    polys = obb2poly(_random_le90(50, seed=1))
    shuffled = polys.unflatten(-1, (4, 2))[:, [0, 2, 1, 3]].flatten(-2)  # self-crossing order
    torch.testing.assert_close(poly2obb_min_area(shuffled), poly2obb_min_area(polys))


def test_poly2obb_min_area_encloses_and_is_tighter() -> None:
    gen = torch.Generator().manual_seed(2)
    polys = (
        obb2poly(_random_le90(300, seed=3))
        + (torch.rand(300, 8, generator=gen, dtype=torch.float64) - 0.5) * 6
    )
    fitted = poly2obb_min_area(polys)
    # Every polygon corner lies inside its rectangle.
    corners = polys.unflatten(-1, (4, 2)) - fitted[:, None, :2]
    cos, sin = torch.cos(fitted[:, 4:5]), torch.sin(fitted[:, 4:5])
    u = corners[..., 0] * cos + corners[..., 1] * sin
    v = corners[..., 1] * cos - corners[..., 0] * sin
    assert (u.abs() <= fitted[:, 2:3] / 2 + 1e-9).all()
    assert (v.abs() <= fitted[:, 3:4] / 2 + 1e-9).all()
    # Never smaller than the polygon itself; width is the long side.
    area = fitted[:, 2] * fitted[:, 3]
    assert (area >= _poly_area(polys) - 1e-9).all()
    assert (fitted[:, 2] >= fitted[:, 3]).all()


@pytest.mark.parametrize("shape", [(3, 7), (3, 2)])
def test_poly2obb_min_area_bad_shapes_raise(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="even last dimension"):
        poly2obb_min_area(torch.zeros(shape))


def test_poly2obb_min_area_eight_points_is_minimal() -> None:
    # Union rectangles of two oriented boxes (the relation head's union boxes).
    first, second = _random_le90(100, seed=4), _random_le90(100, seed=5)
    points = torch.cat((obb2poly(first), obb2poly(second)), dim=-1)  # (100, 16)
    fitted = poly2obb_min_area(points)
    corners = points.unflatten(-1, (8, 2)) - fitted[:, None, :2]
    cos, sin = torch.cos(fitted[:, 4:5]), torch.sin(fitted[:, 4:5])
    u = corners[..., 0] * cos + corners[..., 1] * sin
    v = corners[..., 1] * cos - corners[..., 0] * sin
    assert (u.abs() <= fitted[:, 2:3] / 2 + 1e-9).all()
    assert (v.abs() <= fitted[:, 3:4] / 2 + 1e-9).all()
    # No direction of a fine sweep gives a smaller enclosing rectangle.
    sweep = torch.linspace(0, math.pi / 2, 2001, dtype=torch.float64)
    pts = points.unflatten(-1, (8, 2))
    su = (
        pts[:, None, :, 0] * torch.cos(sweep)[:, None]
        + pts[:, None, :, 1] * torch.sin(sweep)[:, None]
    )
    sv = (
        pts[:, None, :, 1] * torch.cos(sweep)[:, None]
        - pts[:, None, :, 0] * torch.sin(sweep)[:, None]
    )
    swept = ((su.amax(-1) - su.amin(-1)) * (sv.amax(-1) - sv.amin(-1))).amin(-1)
    assert (fitted[:, 2] * fitted[:, 3] <= swept + 1e-9).all()
