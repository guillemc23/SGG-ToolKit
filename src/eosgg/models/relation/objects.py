"""Objects of SGDet: which detections enter the relation head, and which class each gets.

With predicted boxes (SGDet) the STAR toolkit does three things the given-box tasks do not
(``RotatedTwoStageDetector_Mul.batch`` and the relation head's SGDet path):

1. :func:`select_detections` keeps the HOD-Net detections above a score threshold, lowering
   the threshold while fewer than two classes are detected, and lists them class by class.
2. :func:`greedy_class_nms` assigns object classes with a greedy per-class NMS over the
   refined class probabilities, once inside RPCM (the classes whose word embeddings feed the
   predicate features) and once in post-processing (the reported classes), with small
   differences between the two that are reproduced here.
3. :func:`class_scores` reads each object's probability for its assigned class.

The horizontal-box (HBB) model differs in small ways that are reproduced too: a lower last
score threshold (:data:`HBB_SGDET_SCORE_THRESHOLDS`), zero-area detections dropped, the class
NMS measured on each detection's per-class boxes, and pair pruning that reads ground-truth
classes matched to the detections (:func:`match_labels`).
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812

from eosgg.models.detectors.roi_head import Detections
from eosgg.ops.hbb import box_iou
from eosgg.ops.rotated import box_iou_rotated

__all__ = [
    "HBB_SGDET_SCORE_THRESHOLDS",
    "SGDET_SCORE_THRESHOLDS",
    "class_overlaps",
    "class_scores",
    "greedy_class_nms",
    "match_labels",
    "select_detections",
]

# Score thresholds tried in turn by the legacy SGDet path (RotatedTwoStageDetector_Mul.batch).
SGDET_SCORE_THRESHOLDS = (0.3, 0.2, 0.1, 0.001, 0.00001)
# The same for the horizontal-box detector (TwoStageDetector_RS_HBB.batch).
HBB_SGDET_SCORE_THRESHOLDS = (0.3, 0.2, 0.1, 0.001, 0.000001)


def select_detections(
    detections: Detections, thresholds: Sequence[float] = SGDET_SCORE_THRESHOLDS
) -> Detections:
    """Keep the detections the legacy SGDet path passes to the relation head.

    The first threshold under which at least two classes keep a detection (score at least
    the threshold) is used; if none qualifies, the last one is. The kept detections are
    listed by class, then by decreasing score within a class (the legacy per-class result
    lists, concatenated). Finally, degenerate boxes are dropped as the legacy code drops them:

    - oriented boxes with an exact zero in the first of the columns ``cx, cy, w, h`` that
      holds one (boxes with a zero side, but only when no centre coordinate is zero);
    - horizontal boxes whose area ``(x2 - x1) * (y2 - y1)`` is exactly zero.

    Args:
        detections: HOD-Net detections of one image, sorted by decreasing score; oriented
            ``(N, 5)`` or horizontal ``(N, 4)`` boxes.
        thresholds: Score thresholds, tried in order (:data:`SGDET_SCORE_THRESHOLDS` or
            :data:`HBB_SGDET_SCORE_THRESHOLDS`).

    Returns:
        The selected detections, in the legacy order.

    Raises:
        ValueError: If ``thresholds`` is empty.
    """
    if not thresholds:
        raise ValueError("at least one score threshold is needed")
    order = detections.scores.argsort(descending=True, stable=True)
    ordered = detections.index(order)
    ordered = ordered.index(ordered.labels.argsort(stable=True))
    for threshold in thresholds:
        keep = (ordered.scores >= threshold).nonzero().squeeze(1)
        if ordered.labels[keep].unique().numel() >= 2:
            break
    selected = ordered.index(keep)
    if selected.boxes.shape[-1] == 4:
        boxes = selected.boxes
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return selected.index((area != 0).nonzero().squeeze(1))
    for column in range(4):
        zero = selected.boxes[:, column] == 0
        if bool(zero.any()):
            selected = selected.index((~zero).nonzero().squeeze(1))
            break
    return selected


def greedy_class_nms(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    threshold: float,
    background: float,
    overwrite: bool,
) -> torch.Tensor:
    """Assign object classes greedily, suppressing a class on overlapping boxes.

    Repeats once per object: take the highest remaining (object, class) probability, give
    the object that class, set that class's probability to 0 on the objects whose box
    overlaps the chosen one by ``threshold`` or more, and set the chosen object's row to
    ``-1``. Ties go to the first entry in row-major order. The overlaps follow the two legacy
    box types:

    - oriented ``(N, 5)`` boxes: rotated IoU, and only *later* objects (higher index) are
      suppressed, because the legacy ``nms_overlaps_rotated`` fills its upper triangle only;
    - horizontal per-class ``(N, C + 1, 4)`` boxes: the IoU of the boxes of the chosen class
      (:func:`class_overlaps`), on every object.

    The two legacy variants differ in the background column and in reassignment:

    - inside RPCM (``nms_per_cls``): ``background=-1.0, overwrite=True``;
    - in post-processing (``obj_prediction_nms``): ``background=0.0, overwrite=False``.

    Args:
        logits: ``(N, C + 1)`` object class logits, background first.
        boxes: ``(N, 5)`` le90 boxes, or ``(N, C + 1, 4)`` horizontal boxes per class
            (background-first columns), the overlaps are measured on.
        threshold: IoU at or above which a box is suppressed.
        background: Value the background column starts with.
        overwrite: Whether a chosen object can be given another class if picked again (only
            possible once every remaining probability is suppressed).

    Returns:
        ``(N,)`` int64 classes on the CPU (``0`` only when the background column wins).

    Raises:
        ValueError: If ``boxes`` is neither ``(N, 5)`` nor ``(N, C + 1, 4)``.
    """
    num = len(logits)
    labels = torch.zeros(num, dtype=torch.int64)
    if num == 0:
        return labels
    prob = F.softmax(logits.float(), dim=-1).cpu()
    prob[:, 0] = background
    width = prob.shape[1]
    per_class = boxes.dim() == 3 and boxes.shape[1:] == (width, 4)
    if per_class:
        # (N, N, C + 1): row ``index`` and column ``cls`` give the objects to suppress.
        overlap = (class_overlaps(boxes.float()) >= threshold).cpu()
    elif boxes.dim() == 2 and boxes.shape[1] == 5:
        overlap = (box_iou_rotated(boxes.float(), boxes.float()) >= threshold).cpu()
        overlap = overlap.triu(diagonal=1)
    else:
        raise ValueError(
            f"boxes must be (N, 5) le90 or (N, {width}, 4) per-class boxes, got "
            f"{tuple(boxes.shape)}"
        )
    for _ in range(num):
        flat = int(prob.argmax())
        index, cls = divmod(flat, width)
        if overwrite or int(labels[index]) <= 0:
            labels[index] = cls
        suppress = overlap[index, :, cls] if per_class else overlap[index]
        prob[suppress, cls] = 0.0
        prob[index] = -1.0
    return labels


def class_overlaps(boxes: torch.Tensor) -> torch.Tensor:
    """IoU of every pair of objects for every class, on their per-class horizontal boxes.

    Reproduces the legacy ``nms_overlaps``, pixel-style ``+ 1`` on the sides included:
    ``inter = clamp(min(x2) - max(x1) + 1, 0) * clamp(min(y2) - max(y1) + 1, 0)`` and
    ``iou = inter / (area_i + area_j - inter)``.

    Args:
        boxes: ``(N, K, 4)`` boxes ``(x1, y1, x2, y2)`` of each object for each class.

    Returns:
        ``(N, N, K)`` IoU, ``[i, j, k]`` between the class-``k`` boxes of objects ``i``
        and ``j``.
    """
    max_xy = torch.minimum(boxes[:, None, :, 2:], boxes[None, :, :, 2:])
    min_xy = torch.maximum(boxes[:, None, :, :2], boxes[None, :, :, :2])
    inter = (max_xy - min_xy + 1.0).clamp(min=0)
    inters = inter[..., 0] * inter[..., 1]
    areas = (boxes[..., 2] - boxes[..., 0] + 1.0) * (boxes[..., 3] - boxes[..., 1] + 1.0)
    union = -inters + areas[None] + areas[:, None]
    return inters / union


def match_labels(
    boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Ground-truth class of each detection, or ``0`` when none overlaps it enough.

    The legacy horizontal-box SGDet path (``TwoStageDetector_RS_HBB.batch``) attaches these
    labels to the detections, and its pair pruning (PPG) reads them: a leak of the ground
    truth into SGDet that :class:`~eosgg.models.relation.head.RelationHead` reproduces only
    when they are passed as its ``filter_labels``.

    Args:
        boxes: ``(N, 4)`` detected boxes ``(x1, y1, x2, y2)``.
        gt_boxes: ``(M, 4)`` ground-truth boxes, same coordinates.
        gt_labels: ``(M,)`` int64 ground-truth classes, from 1.
        threshold: IoU from which a detection takes the class of its best-matching
            ground-truth box (legacy ``Matcher`` high threshold).

    Returns:
        ``(N,)`` int64 classes; ``0`` where the best IoU is below ``threshold`` or there is no
        ground truth.
    """
    labels = torch.zeros(len(boxes), dtype=torch.int64, device=boxes.device)
    if len(gt_boxes) == 0 or len(boxes) == 0:
        return labels
    iou = box_iou(gt_boxes.float(), boxes.float())  # (M, N), as the legacy bbox_overlaps call
    best, index = iou.max(dim=0)
    matched = gt_labels.to(boxes.device)[index]
    return torch.where(best >= threshold, matched, labels)


def class_scores(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Probability of each object's assigned class, background excluded.

    Args:
        logits: ``(N, C + 1)`` object class logits, background first.
        labels: ``(N,)`` int64 assigned classes.

    Returns:
        ``(N,)`` softmax probabilities, ``0`` for objects assigned the background.
    """
    prob = F.softmax(logits.float(), dim=-1)
    prob[:, 0] = 0.0
    return prob.gather(1, labels.to(prob.device)[:, None]).squeeze(1)
