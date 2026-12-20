"""Relation head: from objects on an image to a scored scene graph (PredCls and SGCls).

This is the oriented-box path of the STAR toolkit's ``ROIRelationHead`` at inference with
ground-truth boxes, as ``RotatedTwoStageDetector_Mul`` runs it:

1. Candidate pairs: every ordered pair of objects, pruned by the semantic filter and PPG
   (:mod:`eosgg.models.relation.pairs`).
2. Object features: the detector's RoI head pools each box and embeds it with its shared
   fully connected layers.
3. Union features: the same RoI head pools the minimum-area rectangle around each pair and
   embeds it after adding a convolutional encoding of the pair's layout masks.
4. :class:`~eosgg.models.relation.rpcm.RPCMPredictor` predicts object classes (SGCls) and
   predicates.
5. Post-processing ranks the pairs by ``P(predicate) * P(subject) * P(object)``.

The detector is passed in, not owned: the head only reads its RoI head.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.models.detectors.roi_head import OrientedRoIHead
from eosgg.models.relation.geometry import layout_masks, union_boxes
from eosgg.models.relation.pairs import PairProposalGenerator, SemanticPairFilter, candidate_pairs
from eosgg.models.relation.rpcm import RPCMConfig, RPCMPredictor, Task, onehot_logits

__all__ = ["RelationHead", "RelationHeadConfig", "SceneGraph", "build_scene_graph"]


@dataclass(frozen=True)
class RelationHeadConfig:
    """Settings of the relation head.

    Attributes:
        task: ``"predcls"`` (object classes given) or ``"sgcls"`` (classes predicted).
        rpcm: Predictor widths.
        roi_channels: Channels of the detector's pyramid levels (the layout encoder's output).
        layout_size: Side of the layout masks (legacy ``4 * pooler_resolution - 1``).
        max_pairs: PPG pair budget (legacy: 10,000).
        semantic_filter: Drop pairs whose class combination never carries a relation.
        union_chunk: Pairs whose union features are computed at once (bounds memory).
    """

    task: Task = "predcls"
    rpcm: RPCMConfig = field(default_factory=RPCMConfig)
    roi_channels: int = 256
    layout_size: int = 27
    max_pairs: int = 10_000
    semantic_filter: bool = True
    union_chunk: int = 4096

    def for_task(self, task: Task) -> "RelationHeadConfig":
        """The configuration of the published checkpoints for a task.

        Args:
            task: ``"predcls"`` or ``"sgcls"``.

        Returns:
            A copy with ``task`` set and the legacy graph steps (4 for PredCls, 3 for SGCls).
        """
        steps = 4 if task == "predcls" else 3
        return replace(self, task=task, rpcm=replace(self.rpcm, gcn_steps=steps))


@dataclass
class SceneGraph:
    """Objects and ranked relations of one image.

    Attributes:
        boxes: ``(N, 5)`` le90 object boxes.
        labels: ``(N,)`` int64 object classes, from 1.
        scores: ``(N,)`` object class probabilities (1 for given classes).
        object_logits: ``(N, C + 1)`` object class logits, background first.
        pairs: ``(R, 2)`` int64 ``(subject, object)`` indices, best triple first.
        predicates: ``(R,)`` int64 best predicate of each pair, from 1.
        predicate_scores: ``(R, P + 1)`` predicate probabilities, background first.
        triple_scores: ``(R,)`` ``P(predicate) * P(subject) * P(object)``, decreasing.
    """

    boxes: torch.Tensor
    labels: torch.Tensor
    scores: torch.Tensor
    object_logits: torch.Tensor
    pairs: torch.Tensor
    predicates: torch.Tensor
    predicate_scores: torch.Tensor
    triple_scores: torch.Tensor

    def to(self, device: torch.device | str) -> "SceneGraph":
        """Move every tensor to a device.

        Args:
            device: Target device.

        Returns:
            A new scene graph on ``device``.
        """
        return SceneGraph(**{k: v.to(device) for k, v in vars(self).items()})


def build_scene_graph(
    boxes: torch.Tensor,
    object_logits: torch.Tensor,
    predicate_logits: torch.Tensor,
    pairs: torch.Tensor,
) -> SceneGraph:
    """Rank relations by triple score (legacy ``PostProcessor`` with ground-truth boxes).

    Args:
        boxes: ``(N, 5)`` le90 object boxes.
        object_logits: ``(N, C + 1)`` object class logits, background first.
        predicate_logits: ``(R, P + 1)`` predicate logits, background first.
        pairs: ``(R, 2)`` int64 ``(subject, object)`` indices.

    Returns:
        The scene graph, relations sorted by decreasing triple score.
    """
    object_prob = F.softmax(object_logits, dim=-1)
    object_scores, labels = object_prob[:, 1:].max(dim=1)
    labels = labels + 1
    predicate_prob = F.softmax(predicate_logits, dim=-1)
    predicate_best, predicates = predicate_prob[:, 1:].max(dim=1)
    triple = predicate_best * object_scores[pairs[:, 0]] * object_scores[pairs[:, 1]]
    order = triple.argsort(descending=True, stable=True)
    return SceneGraph(
        boxes=boxes,
        labels=labels,
        scores=object_scores,
        object_logits=object_logits,
        pairs=pairs[order],
        predicates=predicates[order] + 1,
        predicate_scores=predicate_prob[order],
        triple_scores=triple[order],
    )


def _rois(boxes: torch.Tensor) -> torch.Tensor:
    """RoIs of one image.

    Args:
        boxes: ``(K, 5)`` le90 boxes.

    Returns:
        ``(K, 6)`` RoIs ``(0, cx, cy, w, h, angle)``.
    """
    return torch.cat((boxes.new_zeros(len(boxes), 1), boxes), dim=1)


class RelationHead(nn.Module):
    """Pair pruning, object and union features, and RPCM relation prediction.

    Args:
        config: Head settings.
        allowed_pairs: ``(C + 1, C + 1)`` allowed (subject class, object class) matrix of
            the semantic filter (see :func:`~eosgg.models.relation.pairs.allowed_class_pairs`);
            all pairs are allowed when ``None``.
    """

    def __init__(
        self, config: RelationHeadConfig | None = None, allowed_pairs: torch.Tensor | None = None
    ) -> None:
        """Build the layout encoder, the pair pruning and the predictor.

        Args:
            config: Head settings.
            allowed_pairs: Allowed class pairs of the semantic filter.
        """
        super().__init__()
        self.config = config = config or RelationHeadConfig()
        vocab = config.rpcm.num_classes + 1
        channels = config.roi_channels
        # Legacy RelationFeatureExtractor.rect_conv (indices kept for the checkpoints).
        self.rect_conv = nn.Sequential(
            nn.Conv2d(2, channels // 2, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.BatchNorm2d(channels // 2, momentum=0.01),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(channels // 2, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(channels, momentum=0.01),
        )
        if allowed_pairs is None:
            allowed_pairs = torch.ones(vocab, vocab, dtype=torch.bool)
        self.semantic_filter = SemanticPairFilter(allowed_pairs)
        self.ppg = PairProposalGenerator(config.rpcm.num_classes, config.max_pairs)
        self.predictor = RPCMPredictor(config.rpcm)

    def select_pairs(self, boxes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Candidate pairs after the semantic filter and PPG.

        Args:
            boxes: ``(N, 5)`` le90 boxes in input pixels.
            labels: ``(N,)`` int64 classes the filters read, from 1.

        Returns:
            ``(P, 2)`` int64 ``(subject, object)`` indices.
        """
        pairs = candidate_pairs(len(boxes), boxes.device)
        if self.config.semantic_filter:
            pairs = self.semantic_filter(pairs, labels)
        pruned: torch.Tensor = self.ppg(boxes, labels, pairs)
        return pruned

    def union_features(
        self,
        features: Sequence[torch.Tensor],
        roi_head: OrientedRoIHead,
        boxes: torch.Tensor,
        pairs: torch.Tensor,
        image_size: tuple[int, int],
    ) -> torch.Tensor:
        """Embed the union region and layout of each pair.

        Args:
            features: Pyramid levels ``(1, C, H_l, W_l)``, finest first.
            roi_head: The detector's RoI head.
            boxes: ``(N, 5)`` le90 boxes in input pixels.
            pairs: ``(P, 2)`` int64 ``(subject, object)`` indices.
            image_size: ``(width, height)`` of the input image.

        Returns:
            ``(P, fc_channels)`` features: shared box-head embedding of the pooled union
            rectangle plus the encoded layout masks.
        """
        out = []
        for chunk in pairs.split(self.config.union_chunk):
            head, tail = boxes[chunk[:, 0]], boxes[chunk[:, 1]]
            pooled = roi_head.extractor(features, _rois(union_boxes(head, tail)))
            masks = layout_masks(head, tail, image_size, self.config.layout_size)
            out.append(roi_head.bbox_head.shared(pooled + self.rect_conv(masks)))
        return torch.cat(out) if out else boxes.new_zeros(0, roi_head.bbox_head.fc_cls.in_features)

    @torch.no_grad()
    def forward(
        self,
        features: Sequence[torch.Tensor],
        roi_head: OrientedRoIHead,
        boxes: torch.Tensor,
        image_size: tuple[int, int],
        labels: torch.Tensor | None = None,
        filter_labels: torch.Tensor | None = None,
    ) -> SceneGraph:
        """Predict the scene graph of one image.

        Args:
            features: Pyramid levels ``(1, C, H_l, W_l)`` of the image, finest first.
            roi_head: The detector's RoI head (object and union features, SGCls classes).
            boxes: ``(N, 5)`` le90 object boxes in input pixels.
            image_size: ``(width, height)`` of the padded input image.
            labels: ``(N,)`` int64 object classes, from 1; required for PredCls, ignored
                for SGCls.
            filter_labels: ``(N,)`` classes the semantic filter and PPG read. Defaults to
                ``labels`` (PredCls) or the detector's predicted classes (SGCls). The legacy
                SGCls evaluation passes the ground-truth classes here.

        Returns:
            The scene graph; boxes are returned as given.

        Raises:
            ValueError: If ``labels`` is missing in PredCls.
        """
        task = self.config.task
        if task == "predcls" and labels is None:
            raise ValueError("PredCls needs the object labels")
        labels = labels if task == "predcls" else None
        roi_features = roi_head.bbox_head.shared(roi_head.extractor(features, _rois(boxes)))
        logits = None
        if task == "sgcls":
            logits = roi_head.bbox_head.fc_cls(roi_features)
            predicted = logits[:, 1:].argmax(dim=1) + 1
            if filter_labels is None:
                filter_labels = predicted
        elif filter_labels is None:
            filter_labels = labels
        assert filter_labels is not None
        pairs = self.select_pairs(boxes, filter_labels)
        if len(pairs) == 0:
            if logits is None:
                assert labels is not None
                logits = onehot_logits(labels, self.config.rpcm.num_classes + 1)
            object_logits = logits
            empty = boxes.new_zeros(0, self.config.rpcm.num_predicates + 1)
            return build_scene_graph(boxes, object_logits, empty, pairs)
        union = self.union_features(features, roi_head, boxes, pairs, image_size)
        object_logits, predicate_logits = self.predictor(
            roi_features, union, boxes, image_size, pairs, labels=labels, logits=logits
        )
        return build_scene_graph(boxes, object_logits, predicate_logits, pairs)
