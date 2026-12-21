import itertools
import math

import pytest
import torch

from eosgg.data.tiling import sliding_windows, tile_scene_graph, window_objects, window_starts


def _legacy_windows(width: int, height: int, size: int, gap: int, thr: float) -> torch.Tensor:
    """Reference: the legacy get_sliding_window (single size), x-major order."""
    step = size - gap
    x_num = 1 if width <= size else math.ceil((width - size) / step + 1)
    x_start = [step * i for i in range(x_num)]
    if len(x_start) > 1 and x_start[-1] + size > width:
        x_start[-1] = width - size
    y_num = 1 if height <= size else math.ceil((height - size) / step + 1)
    y_start = [step * i for i in range(y_num)]
    if len(y_start) > 1 and y_start[-1] + size > height:
        y_start[-1] = height - size
    start = torch.tensor(list(itertools.product(x_start, y_start)))
    windows = torch.cat((start, start + size), dim=1)
    inside = (windows[:, 2].clamp(max=width) - windows[:, 0]) * (
        windows[:, 3].clamp(max=height) - windows[:, 1]
    )
    rates = inside.double() / (size * size)
    if not (rates > thr).any():
        rates[(rates - rates.max()).abs() < 0.01] = 1
    return windows[rates > thr]


def test_window_starts_flush_last_tile() -> None:
    assert window_starts(1000, 1024, 200) == [0]
    assert window_starts(2000, 1024, 200) == [0, 824, 976]
    assert window_starts(1848, 1024, 200) == [0, 824]
    starts = window_starts(30000, 1024, 200)
    assert starts[-1] == 30000 - 1024
    assert all(b - a <= 824 for a, b in itertools.pairwise(starts))


def test_window_starts_validates() -> None:
    with pytest.raises(ValueError, match="gap < size"):
        window_starts(100, 10, 10)


@pytest.mark.parametrize(
    ("width", "height"), [(3584, 2048), (500, 300), (1024, 1024), (31096, 27860), (900, 5000)]
)
def test_sliding_windows_match_legacy(width: int, height: int) -> None:
    ours = sliding_windows(width, height, 1024, 200, 0.6)
    ref = _legacy_windows(width, height, 1024, 200, 0.6)
    assert ours.tolist() == ref.tolist()  # same windows in the same (column-major) order
    assert (ours[:, 2] - ours[:, 0] == 1024).all()


def test_small_image_keeps_one_window() -> None:
    windows = sliding_windows(100, 80, 1024, 200, 0.6)
    assert windows.tolist() == [[0, 0, 1024, 1024]]


def test_tile_scene_graph_assigns_objects_and_relations() -> None:
    windows = torch.tensor([[0, 0, 100, 100], [80, 0, 180, 100]])
    boxes = torch.tensor(
        [
            [20.0, 50.0, 10.0, 4.0, 0.0],  # only in window 0
            [90.0, 50.0, 10.0, 4.0, 0.0],  # fully in both (80..100 overlap)
            [100.0, 20.0, 20.0, 4.0, 0.0],  # half in window 0, whole in window 1
            [150.0, 50.0, 10.0, 4.0, 0.0],  # only in window 1
        ],
        dtype=torch.float64,
    )
    relations = torch.tensor([[0, 1, 5], [1, 3, 6], [3, 0, 7], [2, 1, 8]])
    tiles = tile_scene_graph(boxes, relations, windows, iof_thr=0.4)
    assert tiles[0].object_index.tolist() == [0, 1, 2]
    assert tiles[0].truncated.tolist() == [False, False, True]
    assert tiles[0].relations.tolist() == [[0, 1, 5], [2, 1, 8]]
    assert tiles[1].object_index.tolist() == [1, 2, 3]
    assert tiles[1].truncated.tolist() == [False, False, False]
    assert tiles[1].relations.tolist() == [[0, 2, 6], [1, 0, 8]]
    # A stricter threshold drops the half-covered object from window 0 only.
    strict = tile_scene_graph(boxes, relations, windows, iof_thr=0.6)
    assert strict[0].object_index.tolist() == [0, 1]
    assert strict[1].object_index.tolist() == [1, 2, 3]


def test_tile_scene_graph_empty() -> None:
    windows = torch.tensor([[0, 0, 10, 10]])
    tiles = tile_scene_graph(
        torch.zeros(0, 5), torch.zeros(0, 3, dtype=torch.int64), windows, iof_thr=0.1
    )
    assert tiles[0].object_index.numel() == 0
    assert tiles[0].relations.shape == (0, 3)


def test_window_objects_use_the_polygon_area_inside_the_window() -> None:
    polygons = torch.tensor(
        [
            [10, 10, 20, 10, 20, 20, 10, 20],  # whole in the first window only
            [90, 10, 110, 10, 110, 20, 90, 20],  # half in the first, whole in the second
            [180, 30, 200, 30, 200, 40, 180, 40],  # half in the second, past the image
            [72, 50, 92, 50, 92, 60, 72, 60],  # whole in the first, 10% in the second
        ],
        dtype=torch.float64,
    )
    windows = torch.tensor([[0, 0, 100, 100], [90, 0, 190, 100]])
    assert [t.tolist() for t in window_objects(polygons, windows)] == [[0, 3], [1]]
    assert [t.tolist() for t in window_objects(polygons, windows, iof_thr=0.5)] == [
        [0, 1, 3],
        [1, 2],
    ]
    assert [len(t) for t in window_objects(torch.zeros(0, 8), windows)] == [0, 0]
