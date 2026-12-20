"""Operators for horizontal (axis-aligned) bounding boxes.

Boxes are rows ``(x1, y1, x2, y2)`` in continuous pixel coordinates (width is ``x2 - x1``).
NMS and RoI align come straight from :mod:`torchvision.ops` and are re-exported here so callers
have a single import location for HBB and OBB operators.
"""

from typing import Literal

import torch
from torchvision.ops import batched_nms, box_area, nms, roi_align

__all__ = ["batched_nms", "box_area", "box_iou", "nms", "roi_align"]

IoUMode = Literal["iou", "iof"]


def box_iou(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    mode: IoUMode = "iou",
    aligned: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute overlaps between horizontal boxes.

    This replaces mmdet's ``bbox_overlaps``. ``"iou"`` is intersection over union and
    ``"iof"`` is intersection over the area of the box from ``boxes1`` (the foreground).

    Args:
        boxes1: Boxes of shape ``(N, 4)`` as ``(x1, y1, x2, y2)``.
        boxes2: Boxes of shape ``(M, 4)`` as ``(x1, y1, x2, y2)``. Must have ``M == N`` when
            ``aligned`` is true.
        mode: ``"iou"`` or ``"iof"``.
        aligned: If true, compare ``boxes1[i]`` with ``boxes2[i]`` only.
        eps: Lower bound on the denominator to avoid division by zero.

    Returns:
        Overlaps of shape ``(N, M)``, or ``(N,)`` when ``aligned`` is true, with the dtype of
        the inputs.

    Raises:
        ValueError: If a box tensor is not ``(K, 4)``, if ``mode`` is unknown, or if
            ``aligned`` is true and ``N != M``.
    """
    for name, boxes in (("boxes1", boxes1), ("boxes2", boxes2)):
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"{name} must have shape (K, 4), got {tuple(boxes.shape)}")
    if mode not in ("iou", "iof"):
        raise ValueError(f"mode must be 'iou' or 'iof', got {mode!r}")
    if aligned and boxes1.shape[0] != boxes2.shape[0]:
        raise ValueError(
            f"aligned mode needs equal box counts, got {boxes1.shape[0]} and {boxes2.shape[0]}"
        )

    area1: torch.Tensor = box_area(boxes1)
    area2: torch.Tensor = box_area(boxes2)
    if aligned:
        lt = torch.maximum(boxes1[:, :2], boxes2[:, :2])
        rb = torch.minimum(boxes1[:, 2:], boxes2[:, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        union = area1 + area2 - inter if mode == "iou" else area1
    else:
        lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
        rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]
        union = area1[:, None] + area2[None, :] - inter if mode == "iou" else area1[:, None]
    return inter / union.clamp(min=eps)
