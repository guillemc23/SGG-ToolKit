"""Oriented R-CNN second stage: rotated RoI features, box head and per-class NMS.

Ports of mmrotate's ``RotatedSingleRoIExtractor``, ``RotatedShared2FCBBoxHead`` and
``multiclass_nms_rotated`` as used by ``OrientedStandardRoIHead`` at inference.

Class indices follow the eosgg convention: ``0`` is the background and objects are
``1 .. num_classes`` (mmdet puts the background last; the weight converter reorders the
classifier).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.models.detectors.coders import DeltaXYWHACoder
from eosgg.ops.roi_align_rotated import roi_align_rotated
from eosgg.ops.rotated import batched_nms_rotated

__all__ = [
    "Detections",
    "OrientedRoIHead",
    "RoITestConfig",
    "RotatedBBoxHead",
    "RotatedRoIExtractor",
    "multiclass_nms_rotated",
]


@dataclass(frozen=True)
class RoITestConfig:
    """Detection filtering at inference.

    Attributes:
        score_thr: Class scores at or below this value are discarded.
        iou_threshold: Rotated IoU above which a detection suppresses lower-scoring ones of
            the same class.
        max_per_img: Detections kept per image (``0`` keeps all).
    """

    score_thr: float = 0.05
    iou_threshold: float = 0.1
    max_per_img: int = 2000


@dataclass
class Detections:
    """Detections of one image.

    Attributes:
        boxes: ``(N, 5)`` le90 oriented boxes ``(cx, cy, w, h, angle)`` in input pixels.
        scores: ``(N,)`` class scores (softmax probabilities), decreasing.
        labels: ``(N,)`` int64 class indices in ``1 .. num_classes``.
        class_logits: ``(N, num_classes + 1)`` classifier logits of the proposal each
            detection comes from, background first (used as object features by SGG heads).
        proposal_index: ``(N,)`` int64 index of that proposal in the image's proposals.
    """

    boxes: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor
    class_logits: torch.Tensor
    proposal_index: torch.Tensor

    def __len__(self) -> int:
        """Number of detections.

        Returns:
            ``N``.
        """
        return int(self.boxes.shape[0])

    def index(self, keep: torch.Tensor) -> "Detections":
        """Select a subset of the detections.

        Args:
            keep: Boolean mask of shape ``(N,)`` or int64 indices.

        Returns:
            The selected detections.
        """
        return Detections(
            self.boxes[keep],
            self.scores[keep],
            self.labels[keep],
            self.class_logits[keep],
            self.proposal_index[keep],
        )

    @staticmethod
    def cat(parts: Sequence["Detections"]) -> "Detections":
        """Concatenate detections of the same image.

        Args:
            parts: Detections to join; at least one.

        Returns:
            The concatenated detections, in the given order.
        """
        return Detections(
            torch.cat([p.boxes for p in parts]),
            torch.cat([p.scores for p in parts]),
            torch.cat([p.labels for p in parts]),
            torch.cat([p.class_logits for p in parts]),
            torch.cat([p.proposal_index for p in parts]),
        )


class RotatedRoIExtractor(nn.Module):
    """Pool a fixed-size feature grid inside each rotated RoI from one pyramid level.

    The level of a RoI of size ``w x h`` is ``floor(log2(sqrt(w h) / finest_scale))``, clamped
    to the available levels, so RoIs up to ``2 * finest_scale`` pixels use the finest level.

    Args:
        strides: Strides of the pyramid levels used, finest first.
        output_size: Side of the pooled grid.
        sampling_ratio: Bilinear samples per bin along each axis.
        finest_scale: RoI scale mapped to the finest level (mmdet default 56; HOD-Net 16).
    """

    def __init__(
        self,
        strides: Sequence[int] = (4, 8, 16, 32),
        output_size: int = 7,
        sampling_ratio: int = 2,
        finest_scale: float = 16.0,
    ) -> None:
        """Store the configuration.

        Args:
            strides: Strides of the pyramid levels used, finest first.
            output_size: Side of the pooled grid.
            sampling_ratio: Bilinear samples per bin along each axis.
            finest_scale: RoI scale mapped to the finest level.
        """
        super().__init__()
        self.strides = tuple(strides)
        self.output_size = output_size
        self.sampling_ratio = sampling_ratio
        self.finest_scale = finest_scale

    def levels(self, rois: torch.Tensor) -> torch.Tensor:
        """Pyramid level of each RoI.

        Args:
            rois: ``(K, 6)`` RoIs ``(batch_index, cx, cy, w, h, angle)``.

        Returns:
            ``(K,)`` int64 level indices in ``[0, len(strides) - 1]``.
        """
        scale = torch.sqrt(rois[:, 3] * rois[:, 4])
        level = torch.floor(torch.log2(scale / self.finest_scale + 1e-6))
        return level.clamp(0, len(self.strides) - 1).long()

    def forward(self, features: Sequence[torch.Tensor], rois: torch.Tensor) -> torch.Tensor:
        """Pool the RoI features.

        Args:
            features: Pyramid levels of shape ``(B, C, H_l, W_l)``, finest first; only the
                first ``len(strides)`` are used.
            rois: ``(K, 6)`` RoIs ``(batch_index, cx, cy, w, h, angle)`` in input pixels.

        Returns:
            ``(K, C, S, S)`` pooled features with ``S = output_size``.
        """
        channels = features[0].shape[1]
        out = features[0].new_zeros(rois.shape[0], channels, self.output_size, self.output_size)
        levels = self.levels(rois)
        for level, stride in enumerate(self.strides):
            index = (levels == level).nonzero().flatten()
            if index.numel() == 0:
                continue
            out[index] = roi_align_rotated(
                features[level],
                rois[index],
                self.output_size,
                spatial_scale=1.0 / stride,
                sampling_ratio=self.sampling_ratio,
                aligned=True,
                clockwise=True,
            )
        return out


class RotatedBBoxHead(nn.Module):
    """Two shared fully connected layers, then a classifier and a class-agnostic regressor.

    Args:
        in_channels: Channels of the pooled RoI features.
        roi_size: Side of the pooled grid.
        fc_channels: Width of the shared layers.
        num_classes: Object classes, without the background.
    """

    def __init__(
        self,
        in_channels: int = 256,
        roi_size: int = 7,
        fc_channels: int = 1024,
        num_classes: int = 48,
    ) -> None:
        """Build the layers with mmdet's initialisation.

        Args:
            in_channels: Channels of the pooled RoI features.
            roi_size: Side of the pooled grid.
            fc_channels: Width of the shared layers.
            num_classes: Object classes, without the background.
        """
        super().__init__()
        self.num_classes = num_classes
        shared = [
            nn.Linear(in_channels * roi_size * roi_size, fc_channels),
            nn.Linear(fc_channels, fc_channels),
        ]
        for fc in shared:
            nn.init.xavier_uniform_(fc.weight)
            nn.init.zeros_(fc.bias)
        self.shared_fcs = nn.ModuleList(shared)
        self.fc_cls = nn.Linear(fc_channels, num_classes + 1)
        self.fc_reg = nn.Linear(fc_channels, 5)
        nn.init.normal_(self.fc_cls.weight, std=0.01)
        nn.init.normal_(self.fc_reg.weight, std=0.001)
        nn.init.zeros_(self.fc_cls.bias)
        nn.init.zeros_(self.fc_reg.bias)

    def forward(self, roi_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify RoIs and regress their boxes.

        Args:
            roi_features: ``(K, C, S, S)`` pooled features.

        Returns:
            ``(class_logits, deltas)`` of shapes ``(K, num_classes + 1)`` (background first)
            and ``(K, 5)`` (normalised :class:`DeltaXYWHACoder` deltas).
        """
        x = self.shared(roi_features)
        return self.fc_cls(x), self.fc_reg(x)

    def shared(self, roi_features: torch.Tensor) -> torch.Tensor:
        """Embed RoIs with the shared fully connected layers.

        The relation head reuses these embeddings as object and union-region features.

        Args:
            roi_features: ``(K, C, S, S)`` pooled features.

        Returns:
            ``(K, fc_channels)`` embeddings (after the last ReLU).
        """
        x = roi_features.flatten(1)
        for fc in self.shared_fcs:
            x = F.relu(fc(x))
        return x


def multiclass_nms_rotated(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    score_thr: float,
    iou_threshold: float,
    max_num: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-class rotated NMS over class-agnostic boxes.

    Every (box, class) pair with a score above ``score_thr`` is a candidate, enumerated box
    by box then class by class as in mmrotate; candidates of one class are suppressed only by
    higher-scoring candidates of the same class.

    Args:
        boxes: ``(N, 5)`` le90 oriented boxes.
        scores: ``(N, num_classes + 1)`` class probabilities, background first.
        score_thr: Minimum score (exclusive).
        iou_threshold: Rotated IoU threshold of the suppression.
        max_num: Detections kept (``0`` keeps all).

    Returns:
        ``(boxes, scores, labels, box_index)`` of the kept detections, sorted by decreasing
        score: ``(M, 5)`` boxes, ``(M,)`` scores, ``(M,)`` int64 labels in
        ``1 .. num_classes`` and ``(M,)`` int64 indices into ``boxes``.
    """
    num_classes = scores.shape[1] - 1
    fg = scores[:, 1:].reshape(-1)
    candidates = (fg > score_thr).nonzero().flatten()
    box_index = candidates // num_classes
    labels = candidates % num_classes + 1
    cand_boxes, cand_scores = boxes[box_index], fg[candidates]
    if candidates.numel() == 0:
        return cand_boxes, cand_scores, labels, box_index
    keep = batched_nms_rotated(cand_boxes, cand_scores, labels, iou_threshold)
    if max_num > 0:
        keep = keep[:max_num]
    return cand_boxes[keep], cand_scores[keep], labels[keep], box_index[keep]


class OrientedRoIHead(nn.Module):
    """Second stage of Oriented R-CNN: refine and classify oriented proposals.

    Args:
        in_channels: Channels of the pyramid levels.
        num_classes: Object classes, without the background.
        fc_channels: Width of the shared fully connected layers (HOD-Net: 4096).
        strides: Strides of the pyramid levels used for RoI pooling.
        roi_size: Side of the pooled grid.
        finest_scale: RoI scale mapped to the finest level.
        coder: Box coder; the default is the HOD-Net configuration.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 48,
        fc_channels: int = 1024,
        strides: Sequence[int] = (4, 8, 16, 32),
        roi_size: int = 7,
        finest_scale: float = 16.0,
        coder: DeltaXYWHACoder | None = None,
    ) -> None:
        """Build the RoI extractor and the box head.

        Args:
            in_channels: Channels of the pyramid levels.
            num_classes: Object classes, without the background.
            fc_channels: Width of the shared fully connected layers.
            strides: Strides of the pyramid levels used for RoI pooling.
            roi_size: Side of the pooled grid.
            finest_scale: RoI scale mapped to the finest level.
            coder: Box coder; the default is the HOD-Net configuration.
        """
        super().__init__()
        self.extractor = RotatedRoIExtractor(strides, roi_size, finest_scale=finest_scale)
        self.bbox_head = RotatedBBoxHead(in_channels, roi_size, fc_channels, num_classes)
        self.coder = coder or DeltaXYWHACoder()

    @property
    def num_classes(self) -> int:
        """Object classes, without the background.

        Returns:
            The number of foreground classes.
        """
        return self.bbox_head.num_classes

    def forward(
        self, features: Sequence[torch.Tensor], rois: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify RoIs and regress their boxes.

        Args:
            features: Pyramid levels of shape ``(B, C, H_l, W_l)``, finest first.
            rois: ``(K, 6)`` RoIs ``(batch_index, cx, cy, w, h, angle)``.

        Returns:
            ``(class_logits, deltas)`` of shapes ``(K, num_classes + 1)`` and ``(K, 5)``.
        """
        result: tuple[torch.Tensor, torch.Tensor] = self.bbox_head(self.extractor(features, rois))
        return result

    @torch.no_grad()
    def predict(
        self,
        features: Sequence[torch.Tensor],
        proposals: Sequence[torch.Tensor],
        image_sizes: Sequence[tuple[int, int]],
        config: RoITestConfig | None = None,
    ) -> list[Detections]:
        """Detect objects from proposals.

        Args:
            features: Pyramid levels of shape ``(B, C, H_l, W_l)``, finest first.
            proposals: Per image, ``(K_i, 5)`` or ``(K_i, 6)`` proposals (a sixth column of
                scores is ignored).
            image_sizes: Per image, ``(H, W)`` of the valid (unpadded) image; refined box
                centres are clamped to it.
            config: Detection filtering; defaults to :class:`RoITestConfig`.

        Returns:
            Per image, the detections sorted by decreasing score.
        """
        config = config or RoITestConfig()
        rois = torch.cat(
            [
                torch.cat([p.new_full((len(p), 1), i), p[:, :5]], dim=1)
                for i, p in enumerate(proposals)
            ]
        )
        logits, deltas = self(features, rois)
        counts = [len(p) for p in proposals]
        results = []
        for i, (logit, delta, roi) in enumerate(
            zip(logits.split(counts), deltas.split(counts), rois.split(counts), strict=True)
        ):
            boxes = self.coder.decode(roi[:, 1:], delta, max_shape=image_sizes[i])
            kept_boxes, scores, labels, index = multiclass_nms_rotated(
                boxes,
                F.softmax(logit, dim=-1),
                config.score_thr,
                config.iou_threshold,
                config.max_per_img,
            )
            results.append(Detections(kept_boxes, scores, labels, logit[index], index))
        return results
