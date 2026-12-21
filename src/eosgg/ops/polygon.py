"""Overlap of convex quadrilaterals with axis-aligned windows, in pure PyTorch.

mmrotate's DOTA split tool (``tools/data/dota/split/img_split.py``, ``bbox_overlaps_iof``)
assigns an object to a patch by the shapely area of its polygon inside the patch window,
divided by the polygon's area. :func:`polygon_window_iof` computes the same quantity without
shapely, for convex quadrilaterals (every STAR polygon is one), with the clipping used by
:func:`eosgg.ops.rotated.box_iou_rotated`: the intersection's vertices are the corners of each
shape that lie inside the other plus the edge-edge crossings, and its area is that of their
convex hull.
"""

import torch

from eosgg.ops.rotated import _INSIDE_EPS, _convex_area, _cross, _edge_intersections

__all__ = ["polygon_window_iof"]

# Pairs clipped at once; each needs well under 1 KB of intermediate memory in float64.
_CHUNK_PAIRS = 1 << 17
# Smallest polygon area, as mmrotate's ``np.clip(unions, eps, np.inf)``.
_AREA_EPS = 1e-6


def polygon_window_iof(polygons: torch.Tensor, windows: torch.Tensor) -> torch.Tensor:
    """Fraction of each convex quadrilateral's area inside each window.

    Args:
        polygons: ``(N, 8)`` convex quadrilaterals ``(x1, y1, ..., x4, y4)`` in boundary order
            (clockwise or counter-clockwise), in pixels.
        windows: ``(K, 4)`` axis-aligned windows ``(x1, y1, x2, y2)``, in the same pixels.

    Returns:
        ``(N, K)`` intersection areas over the polygon areas (clipped below at ``1e-6``), in
        ``[0, 1]``, in the dtype of ``polygons`` (integer input gives float64). Pairs whose
        enclosing boxes do not overlap with a positive area are 0, as in mmrotate.

    Raises:
        ValueError: If ``polygons`` is not ``(N, 8)`` or ``windows`` is not ``(K, 4)``.
    """
    if polygons.dim() != 2 or polygons.shape[1] != 8:
        raise ValueError(f"polygons must be (N, 8), got {tuple(polygons.shape)}")
    if windows.dim() != 2 or windows.shape[1] != 4:
        raise ValueError(f"windows must be (K, 4), got {tuple(windows.shape)}")
    dtype = polygons.dtype if polygons.is_floating_point() else torch.float64
    quads = polygons.to(dtype).reshape(-1, 4, 2)
    wins = windows.to(dtype=dtype, device=polygons.device)
    result = quads.new_zeros((quads.shape[0], wins.shape[0]))
    if result.numel() == 0:
        return result

    # Shoelace relative to the first vertex: absolute products of image coordinates would lose
    # most of a small polygon's area to float32 rounding.
    rel = quads - quads[:, :1]
    signed = _cross(rel, rel.roll(-1, dims=1)).sum(dim=1) / 2  # (N,)
    area = signed.abs().clamp(min=_AREA_EPS)
    low, high = quads.amin(dim=1), quads.amax(dim=1)  # (N, 2)
    overlap_w = torch.minimum(high[:, None, 0], wins[None, :, 2]) - torch.maximum(
        low[:, None, 0], wins[None, :, 0]
    )
    overlap_h = torch.minimum(high[:, None, 1], wins[None, :, 3]) - torch.maximum(
        low[:, None, 1], wins[None, :, 1]
    )
    poly_index, win_index = torch.nonzero((overlap_w > 0) & (overlap_h > 0), as_tuple=True)
    for start in range(0, len(poly_index), _CHUNK_PAIRS):
        p = poly_index[start : start + _CHUNK_PAIRS]
        k = win_index[start : start + _CHUNK_PAIRS]
        inter = _quad_window_intersection(quads[p], signed[p], wins[k])
        result[p, k] = inter.minimum(area[p]) / area[p]
    return result


def _quad_window_intersection(
    quads: torch.Tensor, signed_area: torch.Tensor, windows: torch.Tensor
) -> torch.Tensor:
    """Intersection areas of aligned (quadrilateral, window) pairs.

    Args:
        quads: ``(P, 4, 2)`` convex quadrilateral corners in boundary order.
        signed_area: ``(P,)`` shoelace areas of ``quads`` (positive when counter-clockwise in
            a y-up frame), giving their orientation.
        windows: ``(P, 4)`` windows ``(x1, y1, x2, y2)``.

    Returns:
        ``(P,)`` intersection areas.
    """
    # Work in each window's frame: the window becomes (0, 0, w, h), which keeps float32 input
    # accurate on large images.
    origin = windows[:, None, :2]
    local = quads - origin
    size = windows[:, 2:] - windows[:, :2]  # (P, 2)
    zero = torch.zeros_like(size[:, 0])
    rect = torch.stack(
        (
            torch.stack((zero, zero), dim=1),
            torch.stack((size[:, 0], zero), dim=1),
            size,
            torch.stack((zero, size[:, 1]), dim=1),
        ),
        dim=1,
    )  # (P, 4, 2)
    crossings, crossing_valid = _edge_intersections(local, rect)

    tol = _INSIDE_EPS * size.amax(dim=1, keepdim=True)  # (P, 1)
    quad_inside = (
        (local >= -tol[..., None]).all(dim=-1)
        & (local[..., 0] <= size[:, None, 0] + tol)
        & (local[..., 1] <= size[:, None, 1] + tol)
    )

    # A window corner is inside a convex quad when it lies on the inner side of every edge;
    # the inner side follows the quad's orientation.
    edges = local.roll(-1, dims=1) - local  # (P, 4, 2)
    orientation = torch.where(signed_area >= 0, 1.0, -1.0).to(local.dtype)[:, None, None]
    sides = _cross(edges[:, None], rect[:, :, None] - local[:, None]) * orientation  # (P, 4, 4)
    edge_len = edges.norm(dim=-1)[:, None]  # (P, 1, 4)
    rect_inside = (sides >= -_INSIDE_EPS * edge_len * edge_len.amax(-1, keepdim=True)).all(-1)

    points = torch.cat((local, rect, crossings), dim=1)  # (P, 24, 2)
    valid = torch.cat((quad_inside, rect_inside, crossing_valid), dim=1)
    return _convex_area(points, valid)
