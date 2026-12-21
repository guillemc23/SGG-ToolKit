"""Sliding-window tiling of large images and their scene graphs.

STAR images reach 27,860 x 31,096 px, so models see fixed-size tiles. This module is a port of
the legacy ``get_sliding_window`` / ``get_window_obj`` helpers
(``legacy/maskrcnn_benchmark/modeling/detector/img_split_bridge_tools.py``, themselves from
mmrotate's DOTA split tool), extended to keep the relations whose two endpoints both land in
the tile.

Conventions:
    - Windows are ``(K, 4)`` int64 ``(x1, y1, x2, y2)`` in image pixels, all ``size`` wide.
    - Objects are le90 OBBs ``(N, 5)`` ``(cx, cy, w, h, angle)`` in image pixels.
    - Relations are ``(R, 3)`` int64 ``(subject, object, predicate)``.
"""

import math
from dataclasses import dataclass

import torch

from eosgg.ops.obb import hbb2obb
from eosgg.ops.polygon import polygon_window_iof
from eosgg.ops.rotated import box_iou_rotated

__all__ = ["Tile", "sliding_windows", "tile_scene_graph", "window_objects", "window_starts"]


@dataclass
class Tile:
    """One window of an image and the part of the scene graph that falls in it.

    Attributes:
        window: ``(4,)`` int64 ``(x1, y1, x2, y2)`` window in image pixels.
        object_index: ``(n,)`` int64 indices of the kept objects in the source image.
        truncated: ``(n,)`` bool, ``True`` where less than the whole object lies in the window.
        relations: ``(r, 3)`` int64 ``(subject, object, predicate)`` rows, with subject and
            object remapped to tile-local indices (positions in ``object_index``).
    """

    window: torch.Tensor
    object_index: torch.Tensor
    truncated: torch.Tensor
    relations: torch.Tensor


def window_starts(length: int, size: int, gap: int) -> list[int]:
    """Start offsets of sliding windows along one axis.

    Windows advance by ``size - gap``. When the image is longer than one window, the last window
    is moved back so it ends exactly at the image edge (no tile hangs past the border).

    Args:
        length: Image length along the axis, in pixels.
        size: Window size.
        gap: Overlap between consecutive windows; must be smaller than ``size``.

    Returns:
        Sorted start offsets. A single ``0`` when the image fits in one window.

    Raises:
        ValueError: If ``gap >= size`` or either is negative.
    """
    if not 0 <= gap < size:
        raise ValueError(f"need 0 <= gap < size, got size={size}, gap={gap}")
    if length <= size:
        return [0]
    step = size - gap
    count = math.ceil((length - size) / step) + 1
    starts = [step * i for i in range(count)]
    starts[-1] = length - size
    return starts


def sliding_windows(
    width: int, height: int, size: int, gap: int, img_rate_thr: float = 0.6
) -> torch.Tensor:
    """Generate the sliding windows covering an image.

    A window that overhangs a small image (smaller than ``size``) is kept only if the image
    covers more than ``img_rate_thr`` of it; if no window qualifies, the best-covered ones are
    kept, so every image yields at least one window.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        size: Window side, in pixels.
        gap: Overlap between neighbouring windows, in pixels.
        img_rate_thr: Minimum fraction of the window area that must lie inside the image.

    Returns:
        ``(K, 4)`` int64 windows ``(x1, y1, x2, y2)``, ordered column by column (x, then y)
        like the legacy ``get_sliding_window``. The order matters to the HBB HOD-Net, which
        batches tiles in this order and refines only the last tile of a batch.
    """
    xs = window_starts(width, size, gap)
    ys = window_starts(height, size, gap)
    starts = torch.tensor([(x, y) for x in xs for y in ys], dtype=torch.int64)
    windows = torch.cat((starts, starts + size), dim=1)
    inside_w = windows[:, 2].clamp(max=width) - windows[:, 0]
    inside_h = windows[:, 3].clamp(max=height) - windows[:, 1]
    rates = (inside_w * inside_h).double() / (size * size)
    keep = rates > img_rate_thr
    if not keep.any():
        keep = (rates - rates.max()).abs() < 1e-2
    return windows[keep]


def tile_scene_graph(
    boxes: torch.Tensor, relations: torch.Tensor, windows: torch.Tensor, iof_thr: float = 0.1
) -> list[Tile]:
    """Assign objects and relations to windows.

    An object goes to every window that covers at least ``iof_thr`` of its area (intersection
    over the object's own area, with exact rotated geometry). A relation goes to a window when
    both its subject and its object do.

    Args:
        boxes: ``(N, 5)`` le90 OBBs in image pixels.
        relations: ``(R, 3)`` int64 ``(subject, object, predicate)`` rows.
        windows: ``(K, 4)`` windows from :func:`sliding_windows`.
        iof_thr: Minimum fraction of an object's area inside the window.

    Returns:
        One :class:`Tile` per window, in the order of ``windows``.
    """
    num_windows = len(windows)
    if len(boxes) == 0:
        iof = boxes.new_zeros((0, num_windows))
    else:
        iof = box_iou_rotated(boxes, hbb2obb(windows.to(boxes.dtype)), mode="iof")  # (N, K)
    tiles: list[Tile] = []
    remap = torch.full((len(boxes),), -1, dtype=torch.int64)
    for k in range(num_windows):
        column = iof[:, k]
        object_index = torch.nonzero(column >= iof_thr).flatten()
        remap.fill_(-1)
        remap[object_index] = torch.arange(len(object_index))
        if len(relations):
            local = remap[relations[:, :2]]
            keep = (local >= 0).all(dim=1)
            tile_relations = torch.cat((local[keep], relations[keep, 2:]), dim=1)
        else:
            tile_relations = relations.new_zeros((0, 3))
        tiles.append(
            Tile(
                window=windows[k],
                object_index=object_index,
                truncated=column[object_index] < 1 - 1e-6,
                relations=tile_relations,
            )
        )
    return tiles


def window_objects(
    polygons: torch.Tensor, windows: torch.Tensor, iof_thr: float = 0.7
) -> list[torch.Tensor]:
    """Objects of each window, as mmrotate's DOTA split tool assigns them to patches.

    A port of ``get_window_obj`` (``tools/data/dota/split/img_split.py``): an object belongs
    to every window holding at least ``iof_thr`` of its polygon's area. The patch annotation
    keeps the whole object, truncated or not, and ``DOTADataset`` (``difficulty=100``) does
    not ignore the truncated ones.

    Args:
        polygons: ``(N, 8)`` convex quadrilaterals ``(x1, y1, ..., x4, y4)`` in image pixels.
        windows: ``(K, 4)`` windows ``(x1, y1, x2, y2)`` from :func:`sliding_windows`.
        iof_thr: Minimum fraction of a polygon's area inside the window (mmrotate's split
            configs use 0.7).

    Returns:
        Per window, the ``(n,)`` int64 indices of its objects, increasing.
    """
    iof = polygon_window_iof(polygons, windows)  # (N, K)
    return [torch.nonzero(iof[:, k] >= iof_thr).flatten() for k in range(len(windows))]
