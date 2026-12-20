"""IoU and NMS for oriented boxes, implemented in pure PyTorch.

These functions replace ``mmcv.ops.box_iou_rotated``, ``mmcv.ops.nms_rotated`` and mmcv's
``batched_nms`` for rotated boxes. Boxes are ``(cx, cy, w, h, angle)`` rows with the angle in
radians (see :mod:`eosgg.ops.obb` for the convention); the results do not depend on whether the
boxes are le90-regularised.

The intersection of two rectangles is computed by convex polygon clipping: the candidate
vertices are the corners of each box that lie inside the other, plus all edge-edge
intersections (at most 24 points). The valid candidates are sorted by angle around their
centroid and the area follows from the shoelace formula. Everything is vectorised and
differentiable with respect to the box parameters.

Only pairs whose enclosing horizontal boxes overlap are evaluated; all other pairs have zero
intersection, so this pruning is exact and makes large, sparse problems fast.
"""

from typing import Literal

import torch

from eosgg.ops.obb import obb2corners, obb2hbb

__all__ = ["batched_nms_rotated", "box_iou_rotated", "nms_rotated"]

IoUMode = Literal["iou", "iof"]

# Default number of box pairs processed at once by the polygon clipping kernel. Each pair
# needs roughly 1 KB of intermediate memory in float32.
DEFAULT_CHUNK_PAIRS: int = 1 << 18


# Tolerances of the polygon clipping, see _edge_intersections and _points_in_rectangle.
_SEGMENT_EPS = 1e-5
_INSIDE_EPS = 1e-5


def box_iou_rotated(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    mode: IoUMode = "iou",
    aligned: bool = False,
    eps: float = 1e-6,
    chunk_pairs: int = DEFAULT_CHUNK_PAIRS,
) -> torch.Tensor:
    """Compute overlaps between oriented boxes.

    Args:
        boxes1: Oriented boxes of shape ``(N, 5)`` as ``(cx, cy, w, h, angle)``, angle in
            radians.
        boxes2: Oriented boxes of shape ``(M, 5)``, same format. Must have ``M == N`` when
            ``aligned`` is true.
        mode: ``"iou"`` for intersection over union, or ``"iof"`` for intersection over the
            area of the ``boxes1`` box.
        aligned: If true, compare ``boxes1[i]`` with ``boxes2[i]`` only.
        eps: Lower bound on the denominator to avoid division by zero.
        chunk_pairs: Maximum number of box pairs clipped at once; lower it to save memory.

    Returns:
        Overlaps of shape ``(N, M)``, or ``(N,)`` when ``aligned`` is true, with the dtype of
        the inputs. Values are in ``[0, 1]``.

    Raises:
        ValueError: If a box tensor is not ``(K, 5)``, if ``mode`` is unknown, if ``aligned``
            is true and ``N != M``, or if ``chunk_pairs`` is not positive.
    """
    _check_boxes(boxes1, "boxes1")
    _check_boxes(boxes2, "boxes2")
    if mode not in ("iou", "iof"):
        raise ValueError(f"mode must be 'iou' or 'iof', got {mode!r}")
    if chunk_pairs <= 0:
        raise ValueError(f"chunk_pairs must be positive, got {chunk_pairs}")

    area1 = boxes1[:, 2] * boxes1[:, 3]
    area2 = boxes2[:, 2] * boxes2[:, 3]

    if aligned:
        if boxes1.shape[0] != boxes2.shape[0]:
            raise ValueError(
                f"aligned mode needs equal box counts, got {boxes1.shape[0]} and {boxes2.shape[0]}"
            )
        inter = _pair_intersection(boxes1, boxes2, chunk_pairs)
        denom = area1 + area2 - inter if mode == "iou" else area1
        return inter / denom.clamp(min=eps)

    rows, cols = _hbb_overlapping_pairs(obb2hbb(boxes1), obb2hbb(boxes2))
    pair_inter = _pair_intersection(boxes1[rows], boxes2[cols], chunk_pairs)
    inter = boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    inter = inter.index_put((rows, cols), pair_inter)
    denom = area1[:, None] + area2[None, :] - inter if mode == "iou" else area1[:, None]
    return inter / denom.clamp(min=eps)


@torch.no_grad()
def nms_rotated(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Greedy non-maximum suppression for oriented boxes.

    A box is discarded if its IoU with a higher-scoring kept box is strictly greater than
    ``iou_threshold``, as in mmcv and torchvision.

    Args:
        boxes: Oriented boxes of shape ``(N, 5)`` as ``(cx, cy, w, h, angle)``, angle in
            radians.
        scores: Scores of shape ``(N,)``.
        iou_threshold: Boxes overlapping a kept box with IoU above this value are removed.

    Returns:
        Indices of the kept boxes, ``int64`` tensor of shape ``(K,)``, sorted by decreasing
        score.

    Raises:
        ValueError: If ``boxes`` is not ``(N, 5)`` or ``scores`` is not ``(N,)``.
    """
    return _nms_rotated_impl(boxes, scores, None, iou_threshold)


@torch.no_grad()
def batched_nms_rotated(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    idxs: torch.Tensor,
    iou_threshold: float,
) -> torch.Tensor:
    """Per-category non-maximum suppression for oriented boxes.

    Boxes only suppress boxes with the same ``idxs`` value (for example the same class).
    Unlike the coordinate-offset trick used by mmcv and torchvision, categories are kept
    apart by filtering candidate pairs, so float32 precision is not lost on large images.

    Args:
        boxes: Oriented boxes of shape ``(N, 5)`` as ``(cx, cy, w, h, angle)``, angle in
            radians.
        scores: Scores of shape ``(N,)``.
        idxs: Integer category of each box, shape ``(N,)``.
        iou_threshold: Boxes overlapping a kept box of the same category with IoU above this
            value are removed.

    Returns:
        Indices of the kept boxes, ``int64`` tensor of shape ``(K,)``, sorted by decreasing
        score.

    Raises:
        ValueError: If the inputs do not have matching shapes ``(N, 5)``, ``(N,)``, ``(N,)``.
    """
    if idxs.shape != scores.shape:
        raise ValueError(
            f"idxs must have the same shape as scores, got {tuple(idxs.shape)} "
            f"and {tuple(scores.shape)}"
        )
    return _nms_rotated_impl(boxes, scores, idxs, iou_threshold)


def _nms_rotated_impl(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    idxs: torch.Tensor | None,
    iou_threshold: float,
) -> torch.Tensor:
    """Shared greedy NMS used by :func:`nms_rotated` and :func:`batched_nms_rotated`.

    Args:
        boxes: Oriented boxes of shape ``(N, 5)``.
        scores: Scores of shape ``(N,)``.
        idxs: Optional categories of shape ``(N,)``. If given, only same-category pairs can
            suppress each other.
        iou_threshold: IoU above which the lower-scoring box is removed.

    Returns:
        ``int64`` indices of kept boxes, shape ``(K,)``, sorted by decreasing score.

    Raises:
        ValueError: If ``boxes`` is not ``(N, 5)`` or ``scores`` is not ``(N,)``.
    """
    _check_boxes(boxes, "boxes")
    if scores.shape != (boxes.shape[0],):
        raise ValueError(f"scores must have shape ({boxes.shape[0]},), got {tuple(scores.shape)}")
    num = boxes.shape[0]
    if num == 0:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)

    order = torch.sort(scores, descending=True, stable=True).indices
    sorted_boxes = boxes[order]
    rows, cols = _hbb_overlapping_pairs(
        obb2hbb(sorted_boxes), obb2hbb(sorted_boxes), upper_triangle=True
    )
    if idxs is not None:
        sorted_idxs = idxs[order]
        same = sorted_idxs[rows] == sorted_idxs[cols]
        rows, cols = rows[same], cols[same]

    area = sorted_boxes[:, 2] * sorted_boxes[:, 3]
    inter = _pair_intersection(sorted_boxes[rows], sorted_boxes[cols], DEFAULT_CHUNK_PAIRS)
    iou = inter / (area[rows] + area[cols] - inter).clamp(min=1e-6)
    over = iou > iou_threshold
    rows_cpu = rows[over].cpu()
    cols_cpu = cols[over].cpu()

    # Compressed adjacency: for each box i, the lower-scoring boxes it suppresses.
    perm = torch.argsort(rows_cpu, stable=True)
    rows_cpu, cols_cpu = rows_cpu[perm], cols_cpu[perm]
    counts = torch.bincount(rows_cpu, minlength=num)
    offsets = torch.zeros(num + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)
    starts, ends, neighbours = offsets.tolist(), offsets[1:].tolist(), cols_cpu.tolist()

    suppressed = [False] * num
    keep: list[int] = []
    for i in range(num):
        if suppressed[i]:
            continue
        keep.append(i)
        for j in neighbours[starts[i] : ends[i]]:
            suppressed[j] = True
    keep_sorted = torch.tensor(keep, dtype=torch.int64, device=boxes.device)
    return order[keep_sorted]


def _hbb_overlapping_pairs(
    hbb1: torch.Tensor,
    hbb2: torch.Tensor,
    upper_triangle: bool = False,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find index pairs whose horizontal boxes have a positive-area intersection.

    Args:
        hbb1: Horizontal boxes of shape ``(N, 4)`` as ``(x1, y1, x2, y2)``.
        hbb2: Horizontal boxes of shape ``(M, 4)`` as ``(x1, y1, x2, y2)``.
        upper_triangle: If true (only meaningful when ``hbb1`` and ``hbb2`` are the same set),
            return only pairs with ``row < col``.
        chunk_rows: Number of rows of the ``(N, M)`` overlap test evaluated at once.

    Returns:
        Two ``int64`` tensors ``(rows, cols)`` of equal length with the overlapping pairs, in
        row-major order.
    """
    row_parts: list[torch.Tensor] = []
    col_parts: list[torch.Tensor] = []
    for start in range(0, hbb1.shape[0], chunk_rows):
        block = hbb1[start : start + chunk_rows]
        overlap_x = torch.minimum(block[:, None, 2], hbb2[None, :, 2]) > torch.maximum(
            block[:, None, 0], hbb2[None, :, 0]
        )
        overlap_y = torch.minimum(block[:, None, 3], hbb2[None, :, 3]) > torch.maximum(
            block[:, None, 1], hbb2[None, :, 1]
        )
        mask = overlap_x & overlap_y
        if upper_triangle:
            row_ids = torch.arange(start, start + block.shape[0], device=hbb1.device)
            col_ids = torch.arange(hbb2.shape[0], device=hbb1.device)
            mask &= row_ids[:, None] < col_ids[None, :]
        r, c = mask.nonzero(as_tuple=True)
        row_parts.append(r + start)
        col_parts.append(c)
    if not row_parts:
        empty = torch.empty(0, dtype=torch.int64, device=hbb1.device)
        return empty, empty.clone()
    return torch.cat(row_parts), torch.cat(col_parts)


def _pair_intersection(
    boxes1: torch.Tensor, boxes2: torch.Tensor, chunk_pairs: int
) -> torch.Tensor:
    """Intersection areas of aligned box pairs, processed in chunks.

    Args:
        boxes1: Oriented boxes of shape ``(P, 5)``.
        boxes2: Oriented boxes of shape ``(P, 5)``.
        chunk_pairs: Maximum number of pairs clipped at once.

    Returns:
        Intersection areas of shape ``(P,)``, at most the area of the smaller box of each pair.
    """
    if boxes1.shape[0] == 0:
        return boxes1.new_zeros(0)
    # Express each pair in the frame of its first box *before* building corners: subtracting
    # two nearby centres is nearly exact, whereas absolute corners on a 30k-pixel image would
    # already carry float32 rounding errors of ~1e-3 pixels.
    shift = boxes1[:, :2]
    local1 = torch.cat((torch.zeros_like(shift), boxes1[:, 2:]), dim=1)
    local2 = torch.cat((boxes2[:, :2] - shift, boxes2[:, 2:]), dim=1)
    parts = [
        _clip_intersection_area(
            obb2corners(local1[start : start + chunk_pairs]),
            obb2corners(local2[start : start + chunk_pairs]),
        )
        for start in range(0, boxes1.shape[0], chunk_pairs)
    ]
    # The clipping tolerances can overshoot by ~1e-5 of the box size, which is not negligible
    # next to a degenerate (zero-width) box; an intersection never exceeds the smaller box.
    smaller = (boxes1[:, 2] * boxes1[:, 3]).minimum(boxes2[:, 2] * boxes2[:, 3])
    return torch.cat(parts).minimum(smaller)


def _clip_intersection_area(corners1: torch.Tensor, corners2: torch.Tensor) -> torch.Tensor:
    """Intersection area of aligned pairs of rectangles given by their corners.

    Args:
        corners1: Rectangle corners of shape ``(P, 4, 2)``, in boundary order, as returned by
            :func:`eosgg.ops.obb.obb2corners`. Coordinates should be expressed in a local frame
            near the pair (see :func:`_pair_intersection`) for float32 accuracy.
        corners2: Rectangle corners of shape ``(P, 4, 2)``, same layout.

    Returns:
        Intersection areas of shape ``(P,)``.
    """
    c1, c2 = corners1, corners2
    inter_pts, inter_valid = _edge_intersections(c1, c2)
    in1 = _points_in_rectangle(c1, c2)  # corners of box 1 inside box 2
    in2 = _points_in_rectangle(c2, c1)  # corners of box 2 inside box 1

    points = torch.cat((c1, c2, inter_pts), dim=1)  # (P, 24, 2)
    valid = torch.cat((in1, in2, inter_valid), dim=1)  # (P, 24)
    return _convex_area(points, valid)


def _edge_intersections(
    corners1: torch.Tensor, corners2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection points between every edge of one rectangle and every edge of another.

    Args:
        corners1: Corners of shape ``(P, 4, 2)`` in boundary order.
        corners2: Corners of shape ``(P, 4, 2)`` in boundary order.

    Returns:
        A tuple ``(points, valid)`` with intersection points of shape ``(P, 16, 2)`` and a
        boolean mask of shape ``(P, 16)`` marking segment pairs that actually intersect.
        Parallel edges never produce a valid point.
    """
    start1 = corners1[:, :, None, :]  # (P, 4, 1, 2)
    dir1 = (corners1.roll(-1, dims=1) - corners1)[:, :, None, :]
    start2 = corners2[:, None, :, :]  # (P, 1, 4, 2)
    dir2 = (corners2.roll(-1, dims=1) - corners2)[:, None, :, :]

    denom = _cross(dir1, dir2)  # (P, 4, 4)
    offset = start2 - start1
    scale = (dir1.norm(dim=-1) * dir2.norm(dim=-1)).clamp(min=1e-12)
    non_parallel = denom.abs() > 1e-9 * scale
    safe = torch.where(non_parallel, denom, torch.ones_like(denom))
    t = _cross(offset, dir2) / safe
    u = _cross(offset, dir1) / safe
    # Accept crossings just past a segment end: with nearly coincident edges (near-duplicate
    # boxes) float32 rounding pushes true polygon vertices to t or u = 1 + 1e-7.
    lo, hi = -_SEGMENT_EPS, 1 + _SEGMENT_EPS
    valid = non_parallel & (t >= lo) & (t <= hi) & (u >= lo) & (u <= hi)
    points = start1 + t[..., None] * dir1
    return points.flatten(1, 2), valid.flatten(1, 2)


def _points_in_rectangle(points: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
    """Test which points lie inside (or on the border of) a rectangle.

    Args:
        points: Points of shape ``(P, K, 2)``.
        corners: Rectangle corners of shape ``(P, 4, 2)`` in boundary order.

    Returns:
        Boolean mask of shape ``(P, K)``.
    """
    origin = corners[:, 0:1]
    edge_ab = corners[:, 1:2] - origin
    edge_ad = corners[:, 3:4] - origin
    rel = points - origin
    proj_ab = (rel * edge_ab).sum(-1)
    proj_ad = (rel * edge_ad).sum(-1)
    len_ab = (edge_ab * edge_ab).sum(-1)
    len_ad = (edge_ad * edge_ad).sum(-1)
    # Distance tolerance relative to the rectangle size (not to each side): a corner of a
    # near-duplicate box can lie 1e-5 px outside a thin side due to float32 rounding.
    tol = _INSIDE_EPS * (len_ab.sqrt() + len_ad.sqrt()) + 1e-12
    tol_ab = tol * len_ab.sqrt()
    tol_ad = tol * len_ad.sqrt()
    return (
        (proj_ab >= -tol_ab)
        & (proj_ab <= len_ab + tol_ab)
        & (proj_ad >= -tol_ad)
        & (proj_ad <= len_ad + tol_ad)
    )


def _convex_area(points: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Area of the convex polygon formed by the valid points of each set.

    Args:
        points: Candidate vertices of shape ``(P, K, 2)``, unordered, possibly duplicated.
        valid: Boolean mask of shape ``(P, K)`` selecting the polygon's vertices.

    Returns:
        Polygon areas of shape ``(P,)``. Sets with fewer than three distinct valid points
        have zero area.
    """
    mask = valid[..., None].to(points.dtype)
    count = valid.sum(dim=1, keepdim=True).clamp(min=1).to(points.dtype)
    centre = (points * mask).sum(dim=1) / count  # (P, 2)

    with torch.no_grad():
        rel = points - centre[:, None, :]
        angle = torch.atan2(rel[..., 1], rel[..., 0])
        angle = torch.where(valid, angle, torch.full_like(angle, float("inf")))
        order = torch.argsort(angle, dim=1)

    ordered = torch.gather(points, 1, order[..., None].expand_as(points))
    ordered_valid = torch.gather(valid, 1, order)
    # Invalid slots (sorted to the end) collapse onto the first vertex: zero-length edges.
    first = ordered[:, :1].expand_as(ordered)
    ordered = torch.where(ordered_valid[..., None], ordered, first)
    nxt = ordered.roll(-1, dims=1)
    shoelace = ordered[..., 0] * nxt[..., 1] - nxt[..., 0] * ordered[..., 1]
    return shoelace.sum(dim=1).abs() / 2


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """2D cross product ``a.x * b.y - a.y * b.x`` with broadcasting.

    Args:
        a: Vectors of shape ``(..., 2)``.
        b: Vectors of shape ``(..., 2)``, broadcastable with ``a``.

    Returns:
        Scalar cross products of the broadcast shape without the last dimension.
    """
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _check_boxes(boxes: torch.Tensor, name: str) -> None:
    """Validate an oriented box tensor.

    Args:
        boxes: Tensor to check.
        name: Argument name for the error message.

    Raises:
        ValueError: If ``boxes`` is not of shape ``(K, 5)``.
    """
    if boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError(f"{name} must have shape (K, 5), got {tuple(boxes.shape)}")
