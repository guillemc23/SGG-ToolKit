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
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812

from eosgg.models.detectors.roi_head import Detections
from eosgg.ops.rotated import box_iou_rotated

__all__ = ["SGDET_SCORE_THRESHOLDS", "class_scores", "greedy_class_nms", "select_detections"]

# Score thresholds tried in turn by the legacy SGDet path.
SGDET_SCORE_THRESHOLDS = (0.3, 0.2, 0.1, 0.001, 0.00001)


def select_detections(
    detections: Detections, thresholds: Sequence[float] = SGDET_SCORE_THRESHOLDS
) -> Detections:
    """Keep the detections the legacy SGDet path passes to the relation head.

    The first threshold under which at least two classes keep a detection (score at least
    the threshold) is used; if none qualifies, the last one is. The kept detections are
    listed by class, then by decreasing score within a class (the legacy per-class result
    lists, concatenated). Finally, like the legacy code, boxes with an exact zero in the first
    of the columns ``cx, cy, w, h`` that holds one are dropped (degenerate boxes with a zero
    side, but only when no centre coordinate is zero).

    Args:
        detections: HOD-Net detections of one image, sorted by decreasing score.
        thresholds: Score thresholds, tried in order.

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
    """Assign object classes greedily, suppressing a class on overlapping later boxes.

    Repeats once per object: take the highest remaining (object, class) probability, give
    the object that class, set that class's probability to 0 on every *later* object (higher
    index) whose box overlaps the chosen one by ``threshold`` or more, and set the chosen
    object's row to ``-1``. Only later objects are suppressed because the legacy overlap
    matrix fills its upper triangle only. Ties go to the first entry in row-major order. The
    two legacy variants differ in the background column and in reassignment:

    - inside RPCM (``nms_per_cls``): ``background=-1.0, overwrite=True``;
    - in post-processing (``obj_prediction_nms``): ``background=0.0, overwrite=False``.

    Args:
        logits: ``(N, C + 1)`` object class logits, background first.
        boxes: ``(N, 5)`` le90 boxes the overlaps are measured on.
        threshold: Rotated IoU at or above which a later box is suppressed.
        background: Value the background column starts with.
        overwrite: Whether a chosen object can be given another class if picked again (only
            possible once every remaining probability is suppressed).

    Returns:
        ``(N,)`` int64 classes on the CPU (``0`` only when the background column wins).
    """
    num = len(logits)
    labels = torch.zeros(num, dtype=torch.int64)
    if num == 0:
        return labels
    prob = F.softmax(logits.float(), dim=-1).cpu()
    prob[:, 0] = background
    overlap = (box_iou_rotated(boxes.float(), boxes.float()) >= threshold).cpu()
    overlap = overlap.triu(diagonal=1)
    width = prob.shape[1]
    for _ in range(num):
        flat = int(prob.argmax())
        index, cls = divmod(flat, width)
        if overwrite or int(labels[index]) <= 0:
            labels[index] = cls
        prob[overlap[index], cls] = 0.0
        prob[index] = -1.0
    return labels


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
