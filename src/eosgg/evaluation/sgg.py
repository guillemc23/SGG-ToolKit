"""Scene graph generation metrics of the STAR benchmark: MR@K, mMR@K and HMR@K.

STAR relations are one-to-many: a (subject, object) pair can carry several predicates. The
benchmark ports the graph-constrained recall of Neural Motifs (legacy ``sgg_eval.py``,
``SGRecall`` and ``SGMeanRecall``) to that setting:

- every predicted pair keeps its single best predicate, and the pairs are ranked by triple
  score (the order of :class:`~eosgg.models.relation.head.SceneGraph`);
- a ground-truth relation ``(subject, object, predicate)`` is recalled at K if one of the K
  best predictions has the same subject class, predicate and object class, and subject and
  object boxes that each overlap the ground truth with IoU of at least 0.5;
- **MR@K** (multi-label recall) of an image is the number of recalled ground-truth relations
  divided by the number of distinct ground-truth pairs, averaged over images;
- **mMR@K** (mean multi-label recall) averages, for each predicate, its per-image recall over
  the images where it occurs, then averages over all predicates (a predicate that never
  occurs counts as 0, as in the legacy code);
- **HMR@K** is the harmonic mean of MR@K and mMR@K, the paper's main metric.

Two legacy behaviours are kept so that results compare with the published numbers: images
without ground-truth relations and images without predicted pairs are left out of every
average (they are counted in :attr:`SceneGraphMetrics.num_skipped`), and a pair recalled with
two of its predicates (possible when two detections overlap one object) counts twice in MR.

Boxes are le90 ``(cx, cy, w, h, angle)`` (``(N, 5)``) or ``(x1, y1, x2, y2)`` (``(N, 4)``);
ground truth and predictions use the same format and the same pixel frame.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from eosgg.ops.hbb import box_iou
from eosgg.ops.rotated import box_iou_rotated

__all__ = [
    "DEFAULT_KS",
    "ImageMatches",
    "SceneGraphEvaluator",
    "SceneGraphMetrics",
    "harmonic_mean",
    "match_relations",
]

DEFAULT_KS = (1000, 1500, 2000)
"""Cut-offs the legacy evaluation reports; the paper quotes K = 1500 and 2000."""


def _object_iou(gt_boxes: torch.Tensor, boxes: torch.Tensor, pixel_offset: float) -> torch.Tensor:
    """IoU of every ground-truth box with every predicted box.

    Oriented boxes go through :func:`~eosgg.ops.rotated.box_iou_rotated`, which only clips the
    pairs whose enclosing boxes overlap, so a whole image costs little.

    Args:
        gt_boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes.
        boxes: ``(M, 5)`` or ``(M, 4)`` boxes in the same format.
        pixel_offset: Added to ``x2`` and ``y2`` of horizontal boxes before the IoU (``1``
            reproduces the legacy ``boxlist_iou``, whose widths are ``x2 - x1 + 1``).

    Returns:
        ``(N, M)`` IoU, float32.
    """
    gt_boxes, boxes = gt_boxes.float(), boxes.float()
    if gt_boxes.shape[1] == 5:
        return box_iou_rotated(gt_boxes, boxes)
    if pixel_offset:
        offset = boxes.new_tensor([0.0, 0.0, pixel_offset, pixel_offset])
        gt_boxes, boxes = gt_boxes + offset, boxes + offset
    return box_iou(gt_boxes, boxes)


def match_relations(
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_relations: torch.Tensor,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    pairs: torch.Tensor,
    predicates: torch.Tensor,
    iou_threshold: float = 0.5,
    top: int | None = None,
    pixel_offset: float = 0.0,
) -> torch.Tensor:
    """Rank of the first prediction that recalls each ground-truth relation.

    This is the legacy ``_compute_pred_matches`` (triplet labels, then subject and object
    IoU) reduced to what recall needs: ground-truth relation ``g`` is recalled at K exactly
    when ``ranks[g] < K``.

    Args:
        gt_boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal ground-truth boxes.
        gt_labels: ``(N,)`` int64 ground-truth classes, from 1.
        gt_relations: ``(G, 3)`` int64 ``(subject, object, predicate)``, predicate from 1.
        boxes: ``(M, 5)`` or ``(M, 4)`` predicted boxes, the format of ``gt_boxes``.
        labels: ``(M,)`` int64 predicted classes, from 1.
        pairs: ``(R, 2)`` int64 predicted ``(subject, object)`` indices into ``boxes``, best
            first.
        predicates: ``(R,)`` int64 predicted predicate of each pair, from 1.
        iou_threshold: Smallest IoU of a matching subject and object box.
        top: Only the ``top`` best pairs are matched (the largest K); all when ``None``.
        pixel_offset: Added to ``x2`` and ``y2`` of horizontal boxes before the IoU; ``1``
            reproduces the legacy ``x2 - x1 + 1`` widths. Ignored for oriented boxes.

    Returns:
        ``(G,)`` int64 rank (index into ``pairs``) of the first matching prediction, or
        ``-1`` if no prediction matches.

    Raises:
        ValueError: If the box formats differ or a tensor has the wrong shape.
    """
    if gt_boxes.ndim != 2 or gt_boxes.shape[1] not in (4, 5):
        raise ValueError(f"gt_boxes must be (N, 4) or (N, 5), got {tuple(gt_boxes.shape)}")
    if boxes.ndim != 2 or boxes.shape[1] != gt_boxes.shape[1]:
        raise ValueError(
            f"boxes must be (M, {gt_boxes.shape[1]}) like gt_boxes, got {tuple(boxes.shape)}"
        )
    if gt_relations.ndim != 2 or gt_relations.shape[1] != 3:
        raise ValueError(f"gt_relations must be (G, 3), got {tuple(gt_relations.shape)}")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or predicates.shape != pairs.shape[:1]:
        raise ValueError(
            f"pairs must be (R, 2) and predicates (R,), got {tuple(pairs.shape)} and "
            f"{tuple(predicates.shape)}"
        )
    device = gt_boxes.device
    ranks = torch.full((len(gt_relations),), -1, dtype=torch.int64, device=device)
    if top is not None:
        pairs, predicates = pairs[:top], predicates[:top]
    if not len(gt_relations) or not len(pairs):
        return ranks
    gt_relations, pairs = gt_relations.long().to(device), pairs.long().to(device)
    gt_labels, labels = gt_labels.long().to(device), labels.long().to(device)
    boxes, predicates = boxes.to(device), predicates.long().to(device)

    gt_sub, gt_obj, gt_pred = gt_relations.unbind(1)
    sub, obj = pairs.unbind(1)
    same = (
        (gt_labels[gt_sub][:, None] == labels[sub][None, :])
        & (gt_pred[:, None] == predicates[None, :])
        & (gt_labels[gt_obj][:, None] == labels[obj][None, :])
    )
    g, r = same.nonzero(as_tuple=True)
    if not len(g):
        return ranks
    # IoU once per (ground-truth object, predicted object), for the objects of the relations
    # and pairs only: dense images have millions of label-equal candidates.
    gt_used = gt_relations[:, :2].unique()
    used = pairs.unique()
    gt_slot = torch.full((len(gt_boxes),), -1, dtype=torch.int64, device=device)
    gt_slot[gt_used] = torch.arange(len(gt_used), device=device)
    slot = torch.full((len(boxes),), -1, dtype=torch.int64, device=device)
    slot[used] = torch.arange(len(used), device=device)
    close = _object_iou(gt_boxes[gt_used], boxes[used], pixel_offset) >= iou_threshold
    hit = close[gt_slot[gt_sub[g]], slot[sub[r]]] & close[gt_slot[gt_obj[g]], slot[obj[r]]]
    g, r = g[hit], r[hit]
    first = torch.full_like(ranks, len(pairs))
    first = first.scatter_reduce(0, g, r, reduce="amin")
    return torch.where(first < len(pairs), first, ranks)


@dataclass(frozen=True)
class ImageMatches:
    """Matching result of one image, enough to compute every metric at any K.

    Attributes:
        ranks: ``(G,)`` int64 rank of the first prediction recalling each ground-truth
            relation, ``-1`` if none (see :func:`match_relations`).
        predicates: ``(G,)`` int64 ground-truth predicate of each relation, from 1.
        num_pairs: Number of distinct ground-truth ``(subject, object)`` pairs.
    """

    ranks: torch.Tensor
    predicates: torch.Tensor
    num_pairs: int

    def recalled(self, k: int) -> torch.Tensor:
        """Which ground-truth relations are recalled by the K best predictions.

        Args:
            k: Cut-off.

        Returns:
            ``(G,)`` bool.
        """
        return (self.ranks >= 0) & (self.ranks < k)

    def recall(self, k: int) -> float:
        """Multi-label recall of the image at K (legacy ``SGRecall``).

        Args:
            k: Cut-off.

        Returns:
            Recalled relations over distinct ground-truth pairs.
        """
        return int(self.recalled(k).sum()) / self.num_pairs

    def predicate_recall(self, k: int, num_predicates: int) -> torch.Tensor:
        """Per-predicate recall of the image at K (legacy ``SGMeanRecall``).

        Args:
            k: Cut-off.
            num_predicates: Number of predicate classes, without the background.

        Returns:
            ``(num_predicates,)`` float64 recall of predicates 1 to ``num_predicates``;
            ``nan`` for predicates without ground truth in the image.
        """
        count = torch.bincount(self.predicates, minlength=num_predicates + 1)
        hits = torch.bincount(self.predicates[self.recalled(k)], minlength=num_predicates + 1)
        recall = hits.double() / count.double()  # 0 / 0 = nan where the predicate is absent
        return recall[1 : num_predicates + 1]


def harmonic_mean(a: float, b: float) -> float:
    """Harmonic mean of two non-negative numbers (0 if both are 0).

    Args:
        a: First value.
        b: Second value.

    Returns:
        ``2ab / (a + b)``.
    """
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


@dataclass(frozen=True)
class SceneGraphMetrics:
    """MR@K, mMR@K and HMR@K over a set of images (fractions in ``[0, 1]``).

    Attributes:
        ks: Cut-offs.
        recall: ``{K: MR@K}``.
        mean_recall: ``{K: mMR@K}``.
        harmonic_recall: ``{K: HMR@K}``.
        predicate_recall: ``{K: per-predicate mean recall, predicate 1 first}``; a predicate
            without ground truth in any image has 0.
        num_images: Images in the averages.
        num_skipped: Images left out (no ground-truth relations or no predicted pairs).
    """

    ks: tuple[int, ...]
    recall: dict[int, float]
    mean_recall: dict[int, float]
    harmonic_recall: dict[int, float]
    predicate_recall: dict[int, list[float]]
    num_images: int
    num_skipped: int

    def summary(self) -> str:
        """Format the metrics as the paper's table rows (percentages).

        Returns:
            One line per metric, e.g. ``"MR@1500   64.23"``.
        """
        width = max(len(str(k)) for k in self.ks)
        lines = [f"{'':8}" + "".join(f"  K={k:<{width}}" for k in self.ks)]
        for name, values in (
            ("MR", self.recall),
            ("mMR", self.mean_recall),
            ("HMR", self.harmonic_recall),
        ):
            lines.append(
                f"{name:8}" + "".join(f"  {100 * values[k]:>{width + 2}.2f}" for k in self.ks)
            )
        lines.append(f"{self.num_images} images, {self.num_skipped} skipped")
        return "\n".join(lines)


@dataclass
class SceneGraphEvaluator:
    """Accumulate per-image matches and compute the STAR scene graph metrics.

    Args:
        num_predicates: Number of predicate classes, without the background (58 in STAR).
        ks: Cut-offs.
        iou_threshold: Smallest IoU of a matching subject and object box.
        pixel_offset: Added to ``x2`` and ``y2`` of horizontal boxes before the IoU; ``1``
            reproduces the legacy ``x2 - x1 + 1`` widths (it only changes SGDet results).

    Attributes:
        images: Matches of the evaluated images, in update order.
        num_skipped: Images left out of the averages.
    """

    num_predicates: int
    ks: Sequence[int] = DEFAULT_KS
    iou_threshold: float = 0.5
    pixel_offset: float = 0.0
    images: list[ImageMatches] = field(default_factory=list)
    num_skipped: int = 0

    def __post_init__(self) -> None:
        """Validate the settings.

        Raises:
            ValueError: If ``ks`` is empty or holds a non-positive cut-off.
        """
        self.ks = tuple(sorted(set(self.ks)))
        if not self.ks or self.ks[0] <= 0:
            raise ValueError(f"ks must hold positive cut-offs, got {self.ks}")

    def update(
        self,
        boxes: torch.Tensor,
        labels: torch.Tensor,
        pairs: torch.Tensor,
        predicates: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_relations: torch.Tensor,
    ) -> ImageMatches | None:
        """Match one image's predicted scene graph with its ground truth.

        Args:
            boxes: ``(M, 5)`` le90 or ``(M, 4)`` horizontal predicted boxes.
            labels: ``(M,)`` int64 predicted classes, from 1.
            pairs: ``(R, 2)`` int64 ``(subject, object)`` indices, best first.
            predicates: ``(R,)`` int64 best predicate of each pair, from 1.
            gt_boxes: ``(N, 5)`` or ``(N, 4)`` ground-truth boxes, the format of ``boxes``.
            gt_labels: ``(N,)`` int64 ground-truth classes, from 1.
            gt_relations: ``(G, 3)`` int64 ``(subject, object, predicate)``.

        Returns:
            The image's matches, or ``None`` if it is skipped (no ground-truth relations or
            no predicted pairs, as in the legacy evaluation).
        """
        if not len(gt_relations) or not len(pairs):
            self.num_skipped += 1
            return None
        ranks = match_relations(
            gt_boxes,
            gt_labels,
            gt_relations,
            boxes,
            labels,
            pairs,
            predicates,
            self.iou_threshold,
            top=max(self.ks),
            pixel_offset=self.pixel_offset,
        )
        gt_relations = gt_relations.long()
        matches = ImageMatches(
            ranks=ranks.cpu(),
            predicates=gt_relations[:, 2].cpu(),
            num_pairs=len(torch.unique(gt_relations[:, :2], dim=0)),
        )
        self.images.append(matches)
        return matches

    def compute(self) -> SceneGraphMetrics:
        """Average the accumulated images.

        Returns:
            MR@K, mMR@K, HMR@K and the per-predicate mean recall at every cut-off (all 0 if
            no image was evaluated).
        """
        recall: dict[int, float] = {}
        mean_recall: dict[int, float] = {}
        harmonic: dict[int, float] = {}
        per_predicate: dict[int, list[float]] = {}
        for k in self.ks:
            if self.images:
                recall[k] = math.fsum(im.recall(k) for im in self.images) / len(self.images)
                table = torch.stack(
                    [im.predicate_recall(k, self.num_predicates) for im in self.images]
                )
                classes = table.nanmean(dim=0).nan_to_num(0.0)  # absent predicates: 0
            else:
                recall[k] = 0.0
                classes = torch.zeros(self.num_predicates, dtype=torch.float64)
            per_predicate[k] = classes.tolist()
            mean_recall[k] = math.fsum(per_predicate[k]) / self.num_predicates
            harmonic[k] = harmonic_mean(recall[k], mean_recall[k])
        return SceneGraphMetrics(
            ks=tuple(self.ks),
            recall=recall,
            mean_recall=mean_recall,
            harmonic_recall=harmonic,
            predicate_recall=per_predicate,
            num_images=len(self.images),
            num_skipped=self.num_skipped,
        )
