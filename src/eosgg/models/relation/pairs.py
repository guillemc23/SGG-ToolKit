"""Candidate object pairs and their pruning: semantic filter and PPG.

A scene with ``N`` objects has ``N (N - 1)`` ordered (subject, object) pairs, up to millions on
STAR. Following the STAR toolkit, pairs are pruned in two stages before relation prediction:

1. :class:`SemanticPairFilter` (legacy ``sema_sx``) drops pairs whose class combination never
   carries a relation in the training set.
2. :class:`PairProposalGenerator` (PPG, legacy ``PPG.sx_Oriented`` and ``PPG_HBB.sx_HBB``)
   scores the remaining pairs with two small autoencoders trained on the geometry and classes
   of related pairs: a low reconstruction error means a plausible pair. Only the
   ``max_pairs`` best are kept, and only when there are more than ``max_pairs``. Oriented and
   horizontal boxes use different geometry and separately trained autoencoders.

Labels are background-first: ``0`` is the background and objects are ``1 .. num_classes``.
"""

from collections.abc import Iterable

import torch
from torch import nn

from eosgg.data.star_annotations import StarImage
from eosgg.models.relation.geometry import union_boxes
from eosgg.ops.hbb import box_iou
from eosgg.ops.rotated import box_iou_rotated

__all__ = [
    "PairAutoencoder",
    "PairProposalGenerator",
    "SemanticPairFilter",
    "allowed_class_pairs",
    "candidate_pairs",
    "ppg_features",
]


def candidate_pairs(num_objects: int, device: torch.device | None = None) -> torch.Tensor:
    """All ordered pairs of distinct objects, subject-major (legacy ``prepare_test_pairs``).

    Args:
        num_objects: Number of objects ``N``.
        device: Device of the result.

    Returns:
        ``(N (N - 1), 2)`` int64 ``(subject, object)`` indices; empty when ``N < 2`` (the
        legacy code returns a ``[[0, 0]]`` placeholder instead).
    """
    index = torch.arange(num_objects, device=device)
    subject, obj = torch.meshgrid(index, index, indexing="ij")
    keep = subject != obj
    return torch.stack((subject[keep], obj[keep]), dim=1)


def allowed_class_pairs(
    images: Iterable[StarImage], num_classes: int, split: str | None = "train"
) -> torch.Tensor:
    """Class pairs that carry at least one relation in the annotations.

    This replaces the legacy ``SF_list.json`` relation counts: on STAR's training split both
    give the same 145 allowed (subject class, object class) combinations.

    Args:
        images: Annotated images (:func:`eosgg.data.star_annotations.read_cache`).
        num_classes: Object classes, without the background.
        split: Only count images of this split; ``None`` counts every image.

    Returns:
        ``(num_classes + 1, num_classes + 1)`` boolean matrix indexed ``[subject, object]``
        (background row and column false).
    """
    allowed = torch.zeros(num_classes + 1, num_classes + 1, dtype=torch.bool)
    for image in images:
        if split is not None and image.split != split:
            continue
        if len(image.relations) == 0:
            continue
        labels = torch.from_numpy(image.labels)
        relations = torch.from_numpy(image.relations)
        allowed[labels[relations[:, 0]], labels[relations[:, 1]]] = True
    return allowed


class SemanticPairFilter(nn.Module):
    """Keep pairs whose (subject class, object class) combination is allowed.

    Args:
        allowed: ``(C + 1, C + 1)`` boolean matrix indexed ``[subject, object]`` with
            background-first labels (see :func:`allowed_class_pairs`). Stored as a buffer.
    """

    allowed: torch.Tensor

    def __init__(self, allowed: torch.Tensor) -> None:
        """Store the allowed class pairs.

        Args:
            allowed: ``(C + 1, C + 1)`` boolean matrix indexed ``[subject, object]``. It is
                copied, so later changes to the buffer never reach the caller's tensor.

        Raises:
            ValueError: If ``allowed`` is not a square matrix.
        """
        super().__init__()
        if allowed.dim() != 2 or allowed.shape[0] != allowed.shape[1]:
            raise ValueError(f"allowed must be a square matrix, got {tuple(allowed.shape)}")
        self.register_buffer("allowed", allowed.to(torch.bool, copy=True))

    def forward(self, pairs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Filter pairs, keeping their order.

        Args:
            pairs: ``(P, 2)`` int64 ``(subject, object)`` object indices.
            labels: ``(N,)`` int64 object classes, from 1.

        Returns:
            ``(P', 2)`` kept pairs.
        """
        keep = self.allowed[labels[pairs[:, 0]], labels[pairs[:, 1]]]
        return pairs[keep]


class PairAutoencoder(nn.Module):
    """One PPG autoencoder: ``in -> hidden -> code -> hidden -> in`` with a sigmoid output.

    Args:
        in_features: Pair feature size (103 on STAR).
        code: Bottleneck width.
        hidden: Width of the hidden layers.
    """

    def __init__(self, in_features: int = 103, code: int = 25, hidden: int = 50) -> None:
        """Build the encoder and decoder (legacy ``Autoencoder1`` / ``Autoencoder2`` layout).

        Args:
            in_features: Pair feature size.
            code: Bottleneck width.
            hidden: Width of the hidden layers.
        """
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden), nn.ReLU(), nn.Linear(hidden, code), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(code, hidden), nn.ReLU(), nn.Linear(hidden, in_features), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct pair features.

        Args:
            x: ``(P, in_features)`` pair features.

        Returns:
            ``(P, in_features)`` reconstructions in ``(0, 1)``.
        """
        reconstruction: torch.Tensor = self.decoder(self.encoder(x))
        return reconstruction


def ppg_features(
    boxes: torch.Tensor, labels: torch.Tensor, pairs: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Class and geometry features of pairs (legacy ``PPG.calculate_spatialOriented``).

    With ``d`` the distance between the box centres, ``diag`` the box diagonals, ``area`` the
    box areas and ``union`` the area of the smallest rectangle around both boxes, the
    features are: one-hot subject class, one-hot object class, then ``IoU,
    diag_s / diag_o, d / diag_s, d / diag_o, area_s / area_o, area_s / union,
    area_o / union``.

    Oriented boxes use the rotated IoU and the minimum-area oriented union rectangle.
    Horizontal boxes follow ``PPG_HBB.calculate_HBB``: the IoU of mmdet's ``bbox_overlaps``,
    the enclosing horizontal union box, and zeros (or the numerator, for the area ratios)
    where a denominator is zero. A label of ``0`` (an SGDet detection matched to no
    ground-truth box, see :func:`~eosgg.models.relation.objects.match_labels`) is encoded as
    the last class, as the legacy one-hot does.

    Args:
        boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes in input pixels.
        labels: ``(N,)`` int64 object classes, from 1.
        pairs: ``(P, 2)`` int64 ``(subject, object)`` indices.
        num_classes: Object classes, without the background.

    Returns:
        ``(P, 2 * num_classes + 7)`` float32 features.
    """
    head, tail = boxes[pairs[:, 0]].float(), boxes[pairs[:, 1]].float()
    spatial = _hbb_spatial(head, tail) if boxes.shape[-1] == 4 else _obb_spatial(head, tail)
    onehot = torch.eye(num_classes, device=boxes.device)
    return torch.cat(
        (onehot[labels[pairs[:, 0]] - 1], onehot[labels[pairs[:, 1]] - 1], spatial), dim=1
    )


def _obb_spatial(head: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Geometry features of oriented box pairs (see :func:`ppg_features`).

    Args:
        head: ``(P, 5)`` float32 le90 boxes of the subjects.
        tail: ``(P, 5)`` float32 le90 boxes of the objects.

    Returns:
        ``(P, 7)`` float32 features.
    """
    iou = box_iou_rotated(head, tail, aligned=True)
    area_head = head[:, 2] * head[:, 3]
    area_tail = tail[:, 2] * tail[:, 3]
    union = union_boxes(head, tail).double()
    area_union = union[:, 2] * union[:, 3]
    dist = torch.sqrt((tail[:, 0] - head[:, 0]) ** 2 + (tail[:, 1] - head[:, 1]) ** 2)
    diag_head = torch.sqrt(head[:, 2] ** 2 + head[:, 3] ** 2)
    diag_tail = torch.sqrt(tail[:, 2] ** 2 + tail[:, 3] ** 2)
    spatial = torch.stack(
        (
            iou,
            diag_head / diag_tail,
            dist / diag_head,
            dist / diag_tail,
            area_head / area_tail,
            (area_head / area_union).float(),
            (area_tail / area_union).float(),
        ),
        dim=1,
    )
    return spatial


def _hbb_spatial(head: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Geometry features of horizontal box pairs (legacy ``PPG_HBB.calculate_HBB``).

    The legacy code works on the four corners of each box: centres are the means of the
    corner coordinates and diagonals the longest of three corner-to-corner distances (always
    the true diagonal). The arithmetic follows it so the features match in float32.

    Args:
        head: ``(P, 4)`` float32 boxes ``(x1, y1, x2, y2)`` of the subjects.
        tail: ``(P, 4)`` float32 boxes of the objects.

    Returns:
        ``(P, 7)`` float32 features.
    """
    iou = box_iou(head, tail, aligned=True)
    area_head = (head[:, 2] - head[:, 0]) * (head[:, 3] - head[:, 1])
    area_tail = (tail[:, 2] - tail[:, 0]) * (tail[:, 3] - tail[:, 1])
    union = union_boxes(head, tail)
    area_union = (union[:, 2] - union[:, 0]) * (union[:, 3] - union[:, 1])
    centre_head = _corner_mean(head)
    centre_tail = _corner_mean(tail)
    dist = torch.sqrt(((centre_tail - centre_head) ** 2).sum(dim=1))
    diag_head = torch.sqrt((head[:, 2] - head[:, 0]) ** 2 + (head[:, 3] - head[:, 1]) ** 2)
    diag_tail = torch.sqrt((tail[:, 2] - tail[:, 0]) ** 2 + (tail[:, 3] - tail[:, 1]) ** 2)
    zero = torch.zeros_like(dist)
    tail_ok, head_ok = diag_tail != 0, diag_head != 0
    union_zero = area_union == 0
    return torch.stack(
        (
            iou,
            torch.where(tail_ok, diag_head / diag_tail, zero),
            torch.where(head_ok, dist / diag_head, zero),
            torch.where(tail_ok, dist / diag_tail, zero),
            torch.where(area_tail != 0, area_head / area_tail, area_head),
            torch.where(union_zero, area_head, area_head / area_union),
            torch.where(union_zero, area_tail, area_tail / area_union),
        ),
        dim=1,
    )


def _corner_mean(boxes: torch.Tensor) -> torch.Tensor:
    """Centres of horizontal boxes as the mean of their four corners (legacy arithmetic).

    Args:
        boxes: ``(P, 4)`` boxes ``(x1, y1, x2, y2)``.

    Returns:
        ``(P, 2)`` centres ``(cx, cy)``.
    """
    x1, y1, x2, y2 = boxes.unbind(dim=1)
    xs = torch.stack((x1, x2, x2, x1), dim=1)
    ys = torch.stack((y1, y1, y2, y2), dim=1)
    return torch.stack((xs.mean(dim=1), ys.mean(dim=1)), dim=1)


class PairProposalGenerator(nn.Module):
    """PPG: keep the ``max_pairs`` pairs the autoencoders reconstruct best.

    Args:
        num_classes: Object classes, without the background.
        max_pairs: Pair budget; pruning only runs above it.
        chunk_pairs: Pairs scored at once, to bound memory on crowded scenes.
    """

    def __init__(
        self, num_classes: int = 48, max_pairs: int = 10_000, chunk_pairs: int = 262_144
    ) -> None:
        """Build both autoencoders.

        Args:
            num_classes: Object classes, without the background.
            max_pairs: Pair budget.
            chunk_pairs: Pairs scored at once.
        """
        super().__init__()
        self.num_classes = num_classes
        self.max_pairs = max_pairs
        self.chunk_pairs = chunk_pairs
        in_features = 2 * num_classes + 7
        self.model1 = PairAutoencoder(in_features)
        self.model2 = PairAutoencoder(in_features)

    def score(self, features: torch.Tensor) -> torch.Tensor:
        """Reconstruction error of pair features (lower is more plausible).

        The second autoencoder reconstructs the first one's output, as in the legacy code.

        Args:
            features: ``(P, F)`` pair features from :func:`ppg_features`.

        Returns:
            ``(P,)`` mean of the two mean squared reconstruction errors.
        """
        first: torch.Tensor = self.model1(features)
        second: torch.Tensor = self.model2(first)
        error1 = ((first - features) ** 2).mean(dim=1)
        error2 = ((second - features) ** 2).mean(dim=1)
        return 0.5 * error1 + 0.5 * error2

    @torch.no_grad()
    def forward(
        self, boxes: torch.Tensor, labels: torch.Tensor, pairs: torch.Tensor
    ) -> torch.Tensor:
        """Prune pairs to the budget.

        Args:
            boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes in input pixels.
            labels: ``(N,)`` int64 object classes, from 1.
            pairs: ``(P, 2)`` int64 ``(subject, object)`` indices.

        Returns:
            ``pairs`` unchanged when ``P <= max_pairs``; otherwise the ``max_pairs`` pairs with
            the lowest scores, best first (legacy ``torch.topk(..., largest=False)``).
        """
        if len(pairs) <= self.max_pairs:
            return pairs
        scores = torch.cat(
            [
                self.score(ppg_features(boxes, labels, chunk, self.num_classes))
                for chunk in pairs.split(self.chunk_pairs)
            ]
        )
        best = torch.topk(scores, self.max_pairs, largest=False).indices
        return pairs[best]
