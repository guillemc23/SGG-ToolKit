"""Geometric encodings of objects and object pairs used by the relation head.

All boxes are le90 oriented boxes ``(cx, cy, w, h, angle)`` in input-image pixels (radians,
``w >= h``), and ``image_size`` is the padded network input as ``(width, height)``, the size
the legacy ``BoxList`` carries. The formulas follow the STAR toolkit
(``relation_head/utils_motifs.py``, ``utils_relation.py`` and
``roi_relation_feature_extractors.py``) operation by operation, quirks included, so the
encodings match the legacy ones up to float rounding.
"""

import math

import torch

from eosgg.ops.obb import obb2hbb, poly2obb_min_area
from eosgg.ops.raster import fill_poly

__all__ = [
    "box_info",
    "layout_masks",
    "legacy_corners",
    "obb_info",
    "pair_info",
    "union_boxes",
]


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


def box_info(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """Normalised enclosing box and oriented box (legacy ``get_box_info_or``).

    Args:
        boxes: ``(N, 5)`` le90 boxes.
        image_size: ``(width, height)`` of the input image.

    Returns:
        ``(N, 8)`` features ``(x1, y1, x2, y2, cx, cy, w, h)``: the horizontal box enclosing
        the oriented box, then its centre and sides, all divided by
        ``max(width, height, 100)``.
    """
    scale = float(max(max(image_size), 100))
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
    """Minimum-area oriented rectangle around both boxes of each pair.

    Replaces the legacy ``boxlist_union(..., flag2=True)`` (``cv2.minAreaRect`` of the eight
    corners, then le90). The rectangle is computed in float64; for a square union the le90
    angle is ambiguous and may differ from cv2's by 90 degrees.

    Args:
        head: ``(P, 5)`` le90 boxes of the subjects.
        tail: ``(P, 5)`` le90 boxes of the objects.

    Returns:
        ``(P, 5)`` le90 union boxes, in the dtype of ``head``.
    """
    points = torch.cat((legacy_corners(head), legacy_corners(tail)), dim=1)  # (P, 8, 2)
    return poly2obb_min_area(points.flatten(1).double()).to(head.dtype)


def layout_masks(
    head: torch.Tensor, tail: torch.Tensor, image_size: tuple[int, int], size: int = 27
) -> torch.Tensor:
    """Binary masks of both boxes of each pair on a small canvas covering the whole image.

    Reproduces the legacy ``RelationFeatureExtractor.encoder_box``: the boxes are scaled from
    the image to ``size x size`` (``BoxList.resize(..., RS=True)``: centres per axis, sides by
    the geometric mean of the two ratios), their corners rounded away from the centre and
    filled with :func:`eosgg.ops.raster.fill_poly` (``cv2.fillPoly``).

    Args:
        head: ``(P, 5)`` le90 boxes of the subjects.
        tail: ``(P, 5)`` le90 boxes of the objects.
        image_size: ``(width, height)`` of the input image.
        size: Canvas side (the legacy ``4 * pooler_resolution - 1``).

    Returns:
        ``(P, 2, size, size)`` float masks (``1`` inside), subject first.
    """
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
