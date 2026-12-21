"""Object detection mean average precision (mAP), as mmrotate's ``eval_rbbox_map``.

STAR reports detection as PASCAL VOC 2007 mAP at IoU 0.5 (11-point interpolated AP, averaged
over the classes that have ground truth). The matching is mmrotate's ``tpfp_default`` (and
mmdet's, for horizontal boxes): within one image and class, detections are visited by
decreasing score; a detection is a true positive if its best-overlapping ground truth reaches
the IoU threshold and no higher-scoring detection took that ground truth already, otherwise a
false positive (it does not fall back to its second-best ground truth). Detections of all
images are then ranked by score to trace the precision-recall curve of each class.

One deliberate difference: detections with equal scores keep their input order (a stable
sort), where the legacy code used numpy's unstable sort; this only matters for exact ties.

Boxes are le90 ``(cx, cy, w, h, angle)`` (``(N, 5)``) or ``(x1, y1, x2, y2)`` (``(N, 4)``);
classes are numbered from 1, and detections with any other label are ignored.
"""

import math
from dataclasses import dataclass, field
from typing import Literal

import torch

from eosgg.ops.hbb import box_iou
from eosgg.ops.rotated import box_iou_rotated

__all__ = [
    "APMode",
    "DetectionEvaluator",
    "DetectionMetrics",
    "average_precision",
    "match_detections",
]

APMode = Literal["11points", "area"]
"""``"11points"``: VOC 2007 interpolation at recall 0, 0.1, ..., 1; ``"area"``: area under the
precision envelope (VOC 2010 and later)."""

_EPS = torch.finfo(torch.float32).eps


def _iou(boxes1: torch.Tensor, boxes2: torch.Tensor, pixel_offset: float) -> torch.Tensor:
    """IoU matrix of two box sets.

    Args:
        boxes1: ``(M, 5)`` le90 or ``(M, 4)`` horizontal boxes.
        boxes2: ``(N, 5)`` or ``(N, 4)`` boxes in the same format.
        pixel_offset: Added to ``x2`` and ``y2`` of horizontal boxes before the IoU (``1``:
            mmdet's ``use_legacy_coordinate``).

    Returns:
        ``(M, N)`` float32 IoU.
    """
    boxes1, boxes2 = boxes1.float(), boxes2.float()
    if boxes1.shape[1] == 5:
        return box_iou_rotated(boxes1, boxes2)
    if pixel_offset:
        offset = boxes1.new_tensor([0.0, 0.0, pixel_offset, pixel_offset])
        boxes1, boxes2 = boxes1 + offset, boxes2 + offset
    return box_iou(boxes1, boxes2)


def match_detections(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float = 0.5,
    pixel_offset: float = 0.0,
) -> torch.Tensor:
    """Mark the true positives among one image's detections of one class.

    Args:
        boxes: ``(M, 5)`` le90 or ``(M, 4)`` horizontal detected boxes.
        scores: ``(M,)`` detection scores.
        gt_boxes: ``(N, 5)`` or ``(N, 4)`` ground-truth boxes of the class, same format.
        iou_threshold: Smallest IoU of a true positive.
        pixel_offset: Added to ``x2`` and ``y2`` of horizontal boxes before the IoU.

    Returns:
        ``(M,)`` bool, true for the true positives (in input order).

    Raises:
        ValueError: If the box formats differ.
    """
    if boxes.ndim != 2 or gt_boxes.ndim != 2 or boxes.shape[1] != gt_boxes.shape[1]:
        raise ValueError(
            f"boxes and gt_boxes must share the format, got {tuple(boxes.shape)} and "
            f"{tuple(gt_boxes.shape)}"
        )
    positive = torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device)
    if not len(boxes) or not len(gt_boxes):
        return positive
    best_iou, best_gt = _iou(boxes, gt_boxes.to(boxes.device), pixel_offset).max(dim=1)
    order = scores.argsort(descending=True, stable=True)
    position = torch.empty_like(order)
    position[order] = torch.arange(len(order), device=order.device)
    candidate = best_iou >= iou_threshold
    # Each ground truth goes to the first candidate (in score order) that overlaps it best.
    first = torch.full((len(gt_boxes),), len(boxes), dtype=torch.int64, device=boxes.device)
    first = first.scatter_reduce(0, best_gt[candidate], position[candidate], reduce="amin")
    positive[candidate] = first[best_gt[candidate]] == position[candidate]
    return positive


def average_precision(
    recalls: torch.Tensor, precisions: torch.Tensor, mode: APMode = "11points"
) -> float:
    """Average precision of one precision-recall curve (mmdet's ``average_precision``).

    Args:
        recalls: ``(D,)`` recall after each ranked detection.
        precisions: ``(D,)`` precision after each ranked detection.
        mode: ``"11points"`` or ``"area"``.

    Returns:
        The average precision, in ``[0, 1]``.

    Raises:
        ValueError: If ``mode`` is unknown.
    """
    recalls, precisions = recalls.double(), precisions.double()
    if mode == "11points":
        total = 0.0
        for i in range(11):
            above = precisions[recalls >= i * 0.1]  # the legacy np.arange(0, 1 + 1e-3, 0.1)
            total += float(above.max()) if len(above) else 0.0
        return total / 11
    if mode == "area":
        zero, one = recalls.new_zeros(1), recalls.new_ones(1)
        mrec = torch.cat((zero, recalls, one))
        mpre = torch.cat((zero, precisions, zero)).flip(0).cummax(0).values.flip(0)
        step = (mrec[1:] != mrec[:-1]).nonzero().flatten()
        return float(((mrec[step + 1] - mrec[step]) * mpre[step + 1]).sum())
    raise ValueError(f"mode must be '11points' or 'area', got {mode!r}")


@dataclass(frozen=True)
class DetectionMetrics:
    """Detection results per class and their mean.

    Attributes:
        mean_ap: Mean of ``ap`` over the classes with ground truth.
        ap: ``(C,)`` average precision of classes 1 to C (0 without ground truth).
        recall: ``(C,)`` recall with every detection kept.
        num_gts: ``(C,)`` ground-truth objects of each class.
        num_dets: ``(C,)`` detections of each class.
        num_images: Images (or patches) evaluated, one per update.
    """

    mean_ap: float
    ap: list[float]
    recall: list[float]
    num_gts: list[int]
    num_dets: list[int]
    num_images: int

    def summary(self, classes: list[str] | None = None, unit: str = "images") -> str:
        """Format a per-class table and the mAP (percentages).

        Args:
            classes: Names of classes 1 to C; numbers are printed when ``None``.
            unit: What each evaluated item is, for the count on the last line (``"images"``,
                or ``"patches"`` when every update was one patch).

        Returns:
            The table, one class per line, then the mAP.
        """
        names = classes or [str(i + 1) for i in range(len(self.ap))]
        width = max([len(n) for n in names] + [5])
        lines = [f"{'class':<{width}}  {'gts':>6}  {'dets':>7}  {'recall':>6}  {'AP':>6}"]
        for name, ap, recall, gts, dets in zip(
            names, self.ap, self.recall, self.num_gts, self.num_dets, strict=True
        ):
            lines.append(
                f"{name:<{width}}  {gts:>6}  {dets:>7}  {100 * recall:>6.2f}  {100 * ap:>6.2f}"
            )
        lines.append(f"{'mAP':<{width}}  {'':>6}  {'':>7}  {'':>6}  {100 * self.mean_ap:>6.2f}")
        lines.append(f"{self.num_images} {unit}")
        return "\n".join(lines)


@dataclass
class DetectionEvaluator:
    """Accumulate per-image detections and compute the per-class AP and the mAP.

    Args:
        num_classes: Number of object classes, without the background (48 in STAR).
        iou_threshold: Smallest IoU of a true positive.
        mode: AP interpolation, ``"11points"`` (VOC 2007, the STAR benchmark) or ``"area"``.
        pixel_offset: Added to ``x2`` and ``y2`` of horizontal boxes before the IoU (``1``:
            mmdet's ``use_legacy_coordinate``).

    Attributes:
        scores: Per class, the scores of every detection so far.
        positives: Per class, whether each of those detections is a true positive.
        num_gts: Per class, the ground-truth objects so far.
        num_images: Images so far.
    """

    num_classes: int
    iou_threshold: float = 0.5
    mode: APMode = "11points"
    pixel_offset: float = 0.0
    scores: list[list[torch.Tensor]] = field(default_factory=list)
    positives: list[list[torch.Tensor]] = field(default_factory=list)
    num_gts: list[int] = field(default_factory=list)
    num_images: int = 0

    def __post_init__(self) -> None:
        """Create the per-class accumulators.

        Raises:
            ValueError: If ``mode`` is unknown.
        """
        if self.mode not in ("11points", "area"):
            raise ValueError(f"mode must be '11points' or 'area', got {self.mode!r}")
        self.scores = [[] for _ in range(self.num_classes)]
        self.positives = [[] for _ in range(self.num_classes)]
        self.num_gts = [0] * self.num_classes

    def update(
        self,
        boxes: torch.Tensor,
        labels: torch.Tensor,
        scores: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> None:
        """Match one image's detections with its ground truth, class by class.

        Args:
            boxes: ``(M, 5)`` le90 or ``(M, 4)`` horizontal detected boxes.
            labels: ``(M,)`` int64 detected classes, from 1 (others are ignored).
            scores: ``(M,)`` detection scores.
            gt_boxes: ``(N, 5)`` or ``(N, 4)`` ground-truth boxes, the format of ``boxes``.
            gt_labels: ``(N,)`` int64 ground-truth classes, from 1.
        """
        labels, gt_labels = labels.long(), gt_labels.long().to(labels.device)
        gt_boxes = gt_boxes.to(boxes.device)
        for c in range(1, self.num_classes + 1):
            mine, truth = labels == c, gt_labels == c
            self.num_gts[c - 1] += int(truth.sum())
            if not mine.any():
                continue
            hits = match_detections(
                boxes[mine], scores[mine], gt_boxes[truth], self.iou_threshold, self.pixel_offset
            )
            self.scores[c - 1].append(scores[mine].detach().float().cpu())
            self.positives[c - 1].append(hits.cpu())
        self.num_images += 1

    def compute(self) -> DetectionMetrics:
        """Rank each class's detections over all images and compute AP and mAP.

        Returns:
            The metrics (all 0 if nothing was accumulated).
        """
        aps: list[float] = []
        recalls: list[float] = []
        num_dets: list[int] = []
        for c in range(self.num_classes):
            scores = torch.cat(self.scores[c]) if self.scores[c] else torch.zeros(0)
            hits = (
                torch.cat(self.positives[c])
                if self.positives[c]
                else torch.zeros(0, dtype=torch.bool)
            )
            order = scores.argsort(descending=True, stable=True)
            tp = hits[order].double().cumsum(0)
            fp = (~hits[order]).double().cumsum(0)
            recall = tp / max(self.num_gts[c], _EPS)
            precision = tp / torch.clamp(tp + fp, min=_EPS)
            aps.append(average_precision(recall, precision, self.mode))
            recalls.append(float(recall[-1]) if len(recall) else 0.0)
            num_dets.append(len(scores))
        present = [ap for ap, gts in zip(aps, self.num_gts, strict=True) if gts > 0]
        return DetectionMetrics(
            mean_ap=math.fsum(present) / len(present) if present else 0.0,
            ap=aps,
            recall=recalls,
            num_gts=list(self.num_gts),
            num_dets=num_dets,
            num_images=self.num_images,
        )
