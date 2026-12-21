"""Tests for the convex quadrilateral / window IoF against shapely."""

import pytest
import shapely
import torch

from eosgg.ops.polygon import polygon_window_iof


def _shapely_iof(polygons: torch.Tensor, windows: torch.Tensor) -> torch.Tensor:
    """mmrotate's ``bbox_overlaps_iof``, without the enclosing-box pruning."""
    polys = shapely.polygons(polygons.reshape(-1, 4, 2).double().numpy())
    boxes = shapely.box(*windows.double().numpy().T)
    inter = shapely.area(shapely.intersection(polys[:, None], boxes[None, :]))
    area = shapely.area(polys).clip(1e-6)[:, None]
    return torch.from_numpy(inter / area)


def _random_convex_quads(n: int, generator: torch.Generator) -> torch.Tensor:
    """Up to ``n`` convex quads: one point per quadrant around a centre, either orientation."""
    centre = torch.rand(n, 1, 2, generator=generator) * 300
    angles = torch.rand(n, 4, generator=generator) * (torch.pi / 2)
    angles = angles + torch.arange(4) * (torch.pi / 2)
    radius = 5 + torch.rand(n, 4, generator=generator) * 60
    points = centre + radius[..., None] * torch.stack((angles.cos(), angles.sin()), dim=-1)
    edges = points.roll(-1, dims=1) - points
    turns = (
        edges[..., 0] * edges.roll(-1, dims=1)[..., 1]
        - edges[..., 1] * edges.roll(-1, dims=1)[..., 0]
    )
    points = points[(turns > 0).all(dim=1)]  # keep the convex ones
    clockwise = torch.rand(len(points), generator=generator) < 0.5
    points[clockwise] = points[clockwise].flip(1)
    return points.reshape(-1, 8).double()


def test_matches_shapely_on_random_convex_quads() -> None:
    generator = torch.Generator().manual_seed(0)
    polygons = _random_convex_quads(800, generator)
    start = (torch.rand(30, 2, generator=generator) * 280).floor()
    windows = torch.cat((start, start + torch.tensor([[64.0, 48.0]])), dim=1)
    ours = polygon_window_iof(polygons, windows)
    assert len(polygons) > 300 and (ours > 0).sum() > 200 and (ours == 1).sum() > 3
    torch.testing.assert_close(ours, _shapely_iof(polygons, windows), atol=1e-9, rtol=0)


def test_matches_shapely_with_window_inside_the_quad_and_shared_edges() -> None:
    polygons = torch.tensor(
        [
            [0, 0, 100, 0, 100, 100, 0, 100],  # contains the window
            [10, 10, 30, 10, 30, 30, 10, 30],  # edges on the window's edges
            [30, 20, 40, 30, 30, 40, 20, 30],  # diamond with a vertex on the window edge
            [10, 50, 30, 50, 30, 70, 10, 70],  # touches the window along an edge only
        ],
        dtype=torch.float64,
    )
    windows = torch.tensor([[10.0, 10.0, 30.0, 50.0]])
    ours = polygon_window_iof(polygons, windows)
    torch.testing.assert_close(ours, _shapely_iof(polygons, windows), atol=1e-9, rtol=0)
    assert ours[:, 0].tolist() == pytest.approx([0.08, 1.0, 0.5, 0.0])


def test_float32_on_a_large_image_stays_accurate() -> None:
    generator = torch.Generator().manual_seed(1)
    polygons = _random_convex_quads(200, generator) + 25_000
    start = 25_000 + (torch.rand(20, 2, generator=generator) * 280).floor()
    windows = torch.cat((start, start + 64), dim=1)
    ours = polygon_window_iof(polygons.float(), windows.float())
    assert ours.dtype == torch.float32
    torch.testing.assert_close(
        ours.double(), _shapely_iof(polygons.float(), windows), atol=1e-4, rtol=0
    )


def test_empty_inputs_and_shapes() -> None:
    assert polygon_window_iof(torch.zeros(0, 8), torch.zeros(3, 4)).shape == (0, 3)
    assert polygon_window_iof(torch.zeros(2, 8), torch.zeros(0, 4)).shape == (2, 0)
    integer = polygon_window_iof(
        torch.tensor([[0, 0, 2, 0, 2, 2, 0, 2]]), torch.tensor([[1, 0, 9, 9]])
    )
    assert integer.dtype == torch.float64 and integer.item() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="polygons"):
        polygon_window_iof(torch.zeros(2, 5), torch.zeros(1, 4))
    with pytest.raises(ValueError, match="windows"):
        polygon_window_iof(torch.zeros(2, 8), torch.zeros(1, 5))
