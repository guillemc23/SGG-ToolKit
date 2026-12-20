"""Geometric encodings of objects and object pairs used by the relation head.

Boxes are either le90 oriented boxes ``(cx, cy, w, h, angle)`` (radians, ``w >= h``) or
horizontal boxes ``(x1, y1, x2, y2)``, in input-image pixels; the functions that accept both
tell them apart by their last dimension (5 or 4), as the legacy code does. ``image_size`` is
the padded network input as ``(width, height)``, the size the legacy ``BoxList`` carries. The
formulas follow the STAR toolkit (``relation_head/utils_motifs.py``, ``utils_relation.py`` and
``roi_relation_feature_extractors.py``) operation by operation, quirks included, so the
encodings match the legacy ones up to float rounding.
"""

import math

import torch

from eosgg.ops.obb import obb2hbb, poly2obb_min_area
from eosgg.ops.raster import fill_poly

__all__ = [
    "box_info",
    "hbb_info",
    "layout_masks",
    "legacy_corners",
    "obb_info",
    "pair_info",
    "position_info",
    "union_boxes",
]


def _is_hbb(boxes: torch.Tensor) -> bool:
    """Whether boxes are horizontal ``(x1, y1, x2, y2)`` rather than le90 oriented.

    Args:
        boxes: ``(..., 4)`` horizontal or ``(..., 5)`` oriented boxes.

    Returns:
        ``True`` for 4 columns, ``False`` for 5.

    Raises:
        ValueError: For any other number of columns.
    """
    columns = boxes.shape[-1]
    if columns not in (4, 5):
        raise ValueError(f"boxes must have 4 (x1, y1, x2, y2) or 5 (le90) columns, got {columns}")
    return columns == 4


def obb_info(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """Encode oriented boxes relative to the image (legacy ``encode_orientedbox_info``).

    Args:
        boxes: ``(N, 5)`` le90 boxes.
        image_size: ``(width, height)`` of the input image.

    Returns:
        ``(N, 9)`` features ``(w/W, h/H, cx/W, cy/H, w/h, angle, diag/image_diag,
        wh/(WH), cx/cy)``.
    """
    width, height = image_size
    cx, cy, w, h, angle = boxes.split(1, dim=-1)
    diag = torch.sqrt(w**2 + h**2) / math.sqrt(width**2 + height**2)
    info = (
        w / width,
        h / height,
        cx / width,
        cy / height,
        w / h,
        angle,
        diag,
        w * h / (width * height),
        cx / cy,
    )
    return torch.cat(info, dim=-1)


def hbb_info(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """Encode horizontal boxes relative to the image (legacy ``encode_box_info``).

    Sides keep the legacy pixel-style ``+ 1`` (``w = x2 - x1 + 1``) and the centre is
    ``x1 + w / 2``.

    Args:
        boxes: ``(N, 4)`` boxes ``(x1, y1, x2, y2)``.
        image_size: ``(width, height)`` of the input image.

    Returns:
        ``(N, 9)`` features ``(w/W, h/H, cx/W, cy/H, x1/W, y1/H, x2/W, y2/H, wh/(WH))``.
    """
    width, height = image_size
    wh = boxes[:, 2:] - boxes[:, :2] + 1.0
    xy = boxes[:, :2] + 0.5 * wh
    w, h = wh.split(1, dim=-1)
    x, y = xy.split(1, dim=-1)
    x1, y1, x2, y2 = boxes.split(1, dim=-1)
    info = (
        w / width,
        h / height,
        x / width,
        y / height,
        x1 / width,
        y1 / height,
        x2 / width,
        y2 / height,
        w * h / (width * height),
    )
    return torch.cat(info, dim=-1)


def position_info(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """The 9 position features RPCM embeds: :func:`obb_info` or :func:`hbb_info`.

    Args:
        boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes.
        image_size: ``(width, height)`` of the input image.

    Returns:
        ``(N, 9)`` features.
    """
    return hbb_info(boxes, image_size) if _is_hbb(boxes) else obb_info(boxes, image_size)


def box_info(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """Normalised box geometry (legacy ``get_box_info_or`` / ``get_box_info``).

    Args:
        boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes.
        image_size: ``(width, height)`` of the input image.

    Returns:
        ``(N, 8)`` features ``(x1, y1, x2, y2, cx, cy, w, h)`` divided by
        ``max(width, height, 100)``. For an oriented box these are the horizontal box enclosing
        it, then its own centre and sides; for a horizontal box, the box, then its centre and
        sides with the legacy ``+ 1`` (``w = x2 - x1 + 1``).
    """
    scale = float(max(max(image_size), 100))
    if _is_hbb(boxes):
        return _hbb_info(boxes) / scale
    return torch.cat((obb2hbb(boxes), boxes[:, :4]), dim=1) / scale


def _hbb_info(boxes: torch.Tensor) -> torch.Tensor:
    """Legacy ``get_box_info`` without normalisation, keeping its ``+ 1`` on the sides.

    Args:
        boxes: ``(P, 4)`` horizontal boxes ``(x1, y1, x2, y2)``.

    Returns:
        ``(P, 8)`` features ``(x1, y1, x2, y2, cx, cy, w, h)`` with ``w = x2 - x1 + 1``.
    """
    wh = boxes[:, 2:] - boxes[:, :2] + 1.0
    return torch.cat((boxes, boxes[:, :2] + 0.5 * wh, wh), dim=1)


def pair_info(head: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Geometry of box pairs (legacy ``get_box_pair_info_or``).

    The union and intersection are taken on the enclosing horizontal boxes. They reuse the
    legacy pixel-style ``+ 1`` on the sides although the coordinates are normalised; an empty
    intersection is encoded as zeros.

    Args:
        head: ``(P, 8)`` :func:`box_info` rows of the subjects.
        tail: ``(P, 8)`` :func:`box_info` rows of the objects.

    Returns:
        ``(P, 32)`` features ``(head, tail, union info, intersection info)``.
    """
    union = torch.cat(
        (torch.minimum(head[:, :2], tail[:, :2]), torch.maximum(head[:, 2:4], tail[:, 2:4])), dim=1
    )
    inter = torch.cat(
        (torch.maximum(head[:, :2], tail[:, :2]), torch.minimum(head[:, 2:4], tail[:, 2:4])), dim=1
    )
    empty = (inter[:, 2] < inter[:, 0]) | (inter[:, 3] < inter[:, 1])
    inter_info = _hbb_info(inter).masked_fill(empty[:, None], 0.0)
    return torch.cat((head, tail, _hbb_info(union), inter_info), dim=1)


def legacy_corners(boxes: torch.Tensor) -> torch.Tensor:
    """Corners of oriented boxes in the legacy ``obb2poly_le90`` order and arithmetic.

    Args:
        boxes: ``(N, 5)`` le90 boxes.

    Returns:
        ``(N, 4, 2)`` corners ``(x, y)``: box-frame ``(-w/2, -h/2)``, ``(w/2, -h/2)``,
        ``(w/2, h/2)``, ``(-w/2, h/2)`` rotated by the angle, then shifted to the centre.
    """
    cx, cy, w, h, angle = boxes.unbind(-1)
    half_w, half_h = w * 0.5, h * 0.5
    dx = torch.stack((-half_w, half_w, half_w, -half_w), dim=-1)  # (N, 4)
    dy = torch.stack((-half_h, -half_h, half_h, half_h), dim=-1)
    cos, sin = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    x = (cos * dx + (-sin) * dy) + cx[:, None]
    y = (sin * dx + cos * dy) + cy[:, None]
    return torch.stack((x, y), dim=-1)


def union_boxes(head: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Smallest rectangle around both boxes of each pair.

    For oriented boxes this is the minimum-area oriented rectangle, replacing the legacy
    ``boxlist_union(..., flag2=True)`` (``cv2.minAreaRect`` of the eight corners, then le90).
    It is computed in float64; for a square union the le90 angle is ambiguous and may differ
    from cv2's by 90 degrees. For horizontal boxes it is the enclosing horizontal box
    (legacy ``boxlist_union``).

    Args:
        head: ``(P, 5)`` le90 or ``(P, 4)`` horizontal boxes of the subjects.
        tail: ``(P, 5)`` le90 or ``(P, 4)`` horizontal boxes of the objects.

    Returns:
        ``(P, 5)`` le90 or ``(P, 4)`` horizontal union boxes, in the dtype of ``head``.
    """
    if _is_hbb(head):
        return torch.cat(
            (torch.minimum(head[:, :2], tail[:, :2]), torch.maximum(head[:, 2:], tail[:, 2:])),
            dim=1,
        )
    points = torch.cat((legacy_corners(head), legacy_corners(tail)), dim=1)  # (P, 8, 2)
    return poly2obb_min_area(points.flatten(1).double()).to(head.dtype)


def layout_masks(
    head: torch.Tensor, tail: torch.Tensor, image_size: tuple[int, int], size: int = 27
) -> torch.Tensor:
    """Binary masks of both boxes of each pair on a small canvas covering the whole image.

    Oriented boxes follow the legacy ``RelationFeatureExtractor.encoder_box``: the boxes are
    scaled from the image to ``size x size`` (``BoxList.resize(..., RS=True)``: centres per
    axis, sides by the geometric mean of the two ratios), their corners rounded away from the
    centre and filled with :func:`eosgg.ops.raster.fill_poly` (``cv2.fillPoly``). Horizontal
    boxes follow the legacy ``RelationFeatureExtractor.forward``: the corners are scaled per
    axis and the mask covers the pixels ``floor(x1) <= x <= ceil(x2)``,
    ``floor(y1) <= y <= ceil(y2)``.

    Args:
        head: ``(P, 5)`` le90 or ``(P, 4)`` horizontal boxes of the subjects.
        tail: ``(P, 5)`` le90 or ``(P, 4)`` horizontal boxes of the objects.
        image_size: ``(width, height)`` of the input image.
        size: Canvas side (the legacy ``4 * pooler_resolution - 1``).

    Returns:
        ``(P, 2, size, size)`` float masks (``1`` inside), subject first.
    """
    if _is_hbb(head):
        return _rect_masks(head, tail, image_size, size)
    width, height = image_size
    ratio_w, ratio_h = size / width, size / height
    ratio_side = math.sqrt(ratio_w * ratio_h)
    boxes = torch.cat((head, tail), dim=0)
    scaled = torch.stack(
        (
            boxes[:, 0] * ratio_w,
            boxes[:, 1] * ratio_h,
            boxes[:, 2] * ratio_side,
            boxes[:, 3] * ratio_side,
            boxes[:, 4],
        ),
        dim=1,
    )
    corners = legacy_corners(scaled)
    centre = scaled[:, None, :2]
    rounded = torch.where(corners <= centre, corners.floor(), corners.ceil()).long()
    masks = fill_poly(rounded, size).to(head.dtype)
    return torch.stack(masks.split(len(head)), dim=1)


def _rect_masks(
    head: torch.Tensor, tail: torch.Tensor, image_size: tuple[int, int], size: int
) -> torch.Tensor:
    """Layout masks of horizontal boxes (see :func:`layout_masks`).

    Args:
        head: ``(P, 4)`` boxes of the subjects.
        tail: ``(P, 4)`` boxes of the objects.
        image_size: ``(width, height)`` of the input image.
        size: Canvas side.

    Returns:
        ``(P, 2, size, size)`` float masks, subject first.
    """
    width, height = image_size
    # BoxList.resize without RS: the coordinates times the (float32-rounded) per-axis ratios.
    ratio = torch.tensor([size / width, size / height] * 2, dtype=head.dtype, device=head.device)
    boxes = torch.cat((head, tail), dim=0) * ratio
    low, high = boxes[:, :2].floor().long(), boxes[:, 2:].ceil().long()
    grid = torch.arange(size, device=head.device)
    inside_x = (grid >= low[:, 0, None]) & (grid <= high[:, 0, None])  # (2P, size)
    inside_y = (grid >= low[:, 1, None]) & (grid <= high[:, 1, None])
    masks = (inside_y[:, :, None] & inside_x[:, None, :]).to(head.dtype)
    return torch.stack(masks.split(len(head)), dim=1)
