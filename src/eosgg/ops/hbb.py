"""Operators for horizontal (axis-aligned) bounding boxes.

Boxes are rows ``(x1, y1, x2, y2)`` in continuous pixel coordinates (width is ``x2 - x1``).
NMS and RoI align come straight from :mod:`torchvision.ops` and are re-exported here so callers
have a single import location for HBB and OBB operators. Two category-aware NMS variants are
added: :func:`batched_nms_offset` reproduces mmcv's ``batched_nms`` (used by the mmdet heads)
and :func:`batched_nms_exact` keeps categories apart without moving the boxes.
"""

from typing import Literal

import torch
from torchvision.ops import batched_nms, box_area, nms, roi_align

__all__ = [
    "batched_nms",
    "batched_nms_exact",
    "batched_nms_offset",
    "box_area",
    "box_iou",
    "nms",
    "roi_align",
]

# mmcv's ``batched_nms`` switches from the offset trick to a per-category loop at this size.
MMCV_SPLIT_THRESHOLD = 10000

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


def batched_nms_offset(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    idxs: torch.Tensor,
    iou_threshold: float,
    split_threshold: int = MMCV_SPLIT_THRESHOLD,
) -> torch.Tensor:
    """Per-category NMS computed like mmcv 1.x ``batched_nms``.

    The boxes of category ``c`` are shifted by ``c * (max_coordinate + 1)`` so that
    categories never overlap, and one NMS runs on all of them; from ``split_threshold`` boxes
    on, the NMS runs category by category (still on the shifted boxes) and the kept boxes are
    sorted by score. The shift costs float32 precision on large coordinates, which is why
    :func:`batched_nms_exact` exists; this function is for reproducing mmdet heads.

    Args:
        boxes: ``(N, 4)`` boxes ``(x1, y1, x2, y2)``.
        scores: ``(N,)`` scores.
        idxs: ``(N,)`` int64 categories.
        iou_threshold: IoU above which the lower-scoring box of a pair is removed.
        split_threshold: Number of boxes from which categories are processed one by one.

    Returns:
        ``(K,)`` int64 indices of the kept boxes, sorted by decreasing score.
    """
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)
    offsets = idxs.to(boxes) * (boxes.max() + torch.tensor(1).to(boxes))
    shifted = boxes + offsets[:, None]
    if boxes.shape[0] < split_threshold:
        kept_once: torch.Tensor = nms(shifted, scores, iou_threshold)
        return kept_once
    kept = torch.zeros_like(scores, dtype=torch.bool)
    for category in torch.unique(idxs):
        members = (idxs == category).nonzero().flatten()
        kept[members[nms(shifted[members], scores[members], iou_threshold)]] = True
    keep = kept.nonzero().flatten()
    order = scores[keep].sort(descending=True, stable=True).indices
    return keep[order]


def batched_nms_exact(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    idxs: torch.Tensor,
    iou_threshold: float,
) -> torch.Tensor:
    """Per-category NMS on the boxes as given (no coordinate shift).

    Args:
        boxes: ``(N, 4)`` boxes ``(x1, y1, x2, y2)``.
        scores: ``(N,)`` scores.
        idxs: ``(N,)`` int64 categories.
        iou_threshold: IoU above which the lower-scoring box of a pair is removed.

    Returns:
        ``(K,)`` int64 indices of the kept boxes, sorted by decreasing score.
    """
    kept = torch.zeros_like(scores, dtype=torch.bool)
    for category in torch.unique(idxs):
        members = (idxs == category).nonzero().flatten()
        kept[members[nms(boxes[members], scores[members], iou_threshold)]] = True
    keep = kept.nonzero().flatten()
    order = scores[keep].sort(descending=True, stable=True).indices
    return keep[order]
