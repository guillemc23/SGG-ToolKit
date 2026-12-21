"""Second stages of the HOD-Net detectors: RoI features, box heads and per-class NMS.

- Oriented (OBB detector): ports of mmrotate's ``RotatedSingleRoIExtractor``,
  ``RotatedShared2FCBBoxHead`` and ``multiclass_nms_rotated`` as used by
  ``OrientedStandardRoIHead`` at inference.
- Horizontal (HBB detector): ports of mmdet's ``SingleRoIExtractor``, ``Shared2FCBBoxHead``
  (class-specific regression) and ``multiclass_nms`` as modified by the STAR toolkit's
  ``lib_mmdet`` fork, which also returns the logits and the boxes of every class of each
  detection (``large=True``).

Class indices follow the eosgg convention: ``0`` is the background and objects are
``1 .. num_classes`` (mmdet puts the background last; the weight converter reorders the
classifier).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.models.detectors.coders import DeltaXYWHACoder, DeltaXYWHBBoxCoder
from eosgg.ops.hbb import batched_nms_offset, roi_align
from eosgg.ops.roi_align_rotated import roi_align_rotated
from eosgg.ops.rotated import batched_nms_rotated

__all__ = [
    "HBB_ROI_TEST",
    "BBoxHead",
    "Detections",
    "OrientedRoIHead",
    "RoIExtractor",
    "RoITestConfig",
    "RotatedBBoxHead",
    "RotatedRoIExtractor",
    "StandardRoIHead",
    "multiclass_nms",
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


# Detection filtering of the HBB HOD-Net (``configs/RSHBB``).
HBB_ROI_TEST = RoITestConfig(score_thr=0.05, iou_threshold=0.5, max_per_img=100)


@dataclass
class Detections:
    """Detections of one image.

    Attributes:
        boxes: ``(N, 5)`` le90 oriented boxes ``(cx, cy, w, h, angle)`` (OBB detector) or
            ``(N, 4)`` horizontal boxes ``(x1, y1, x2, y2)`` (HBB detector), in input pixels.
        scores: ``(N,)`` class scores (softmax probabilities), decreasing.
        labels: ``(N,)`` int64 class indices in ``1 .. num_classes``.
        class_logits: ``(N, num_classes + 1)`` classifier logits of the proposal each
            detection comes from, background first (used as object features by SGG heads).
        proposal_index: ``(N,)`` int64 index of that proposal in the image's proposals.
        boxes_per_class: HBB detector only: ``(N, num_classes + 1, 4)`` boxes that the
            proposal regresses to for every class (column ``c`` for class ``c``; column 0
            repeats class 1, as in the legacy code), else ``None``.
    """

    boxes: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor
    class_logits: torch.Tensor
    proposal_index: torch.Tensor
    boxes_per_class: torch.Tensor | None = None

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
            None if self.boxes_per_class is None else self.boxes_per_class[keep],
        )

    @staticmethod
    def cat(parts: Sequence["Detections"]) -> "Detections":
        """Concatenate detections of the same image.

        Args:
            parts: Detections to join; at least one. Either all or none of them carry
                ``boxes_per_class``.

        Returns:
            The concatenated detections, in the given order.

        Raises:
            ValueError: If only some parts carry ``boxes_per_class``.
        """
        per_class = [p.boxes_per_class for p in parts]
        if any(b is None for b in per_class) and not all(b is None for b in per_class):
            raise ValueError("either all or none of the parts must carry boxes_per_class")
        return Detections(
            torch.cat([p.boxes for p in parts]),
            torch.cat([p.scores for p in parts]),
            torch.cat([p.labels for p in parts]),
            torch.cat([p.class_logits for p in parts]),
            torch.cat([p.proposal_index for p in parts]),
            None if per_class[0] is None else torch.cat([b for b in per_class if b is not None]),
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


class BBoxHead(nn.Module):
    """Two shared fully connected layers, then a classifier and a box regressor.

    Args:
        in_channels: Channels of the pooled RoI features.
        roi_size: Side of the pooled grid.
        fc_channels: Width of the shared layers.
        num_classes: Object classes, without the background.
        reg_channels: Outputs of the regressor (HBB: ``4 * num_classes``, class-specific).
    """

    def __init__(
        self,
        in_channels: int = 256,
        roi_size: int = 7,
        fc_channels: int = 1024,
        num_classes: int = 48,
        reg_channels: int | None = None,
    ) -> None:
        """Build the layers with mmdet's initialisation.

        Args:
            in_channels: Channels of the pooled RoI features.
            roi_size: Side of the pooled grid.
            fc_channels: Width of the shared layers.
            num_classes: Object classes, without the background.
            reg_channels: Outputs of the regressor; ``None`` means ``4 * num_classes``.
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
        self.fc_reg = nn.Linear(
            fc_channels, 4 * num_classes if reg_channels is None else reg_channels
        )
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
            and ``(K, reg_channels)`` (normalised box-coder deltas).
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


class RotatedBBoxHead(BBoxHead):
    """Box head of Oriented R-CNN: a class-agnostic regressor of five ``DeltaXYWHA`` deltas.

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
        """Build the layers.

        Args:
            in_channels: Channels of the pooled RoI features.
            roi_size: Side of the pooled grid.
            fc_channels: Width of the shared layers.
            num_classes: Object classes, without the background.
        """
        super().__init__(in_channels, roi_size, fc_channels, num_classes, reg_channels=5)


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


class RoIExtractor(nn.Module):
    """Pool a fixed-size feature grid inside each horizontal RoI from one pyramid level.

    Uses torchvision's ``roi_align`` with ``aligned=True`` and adaptive sampling
    (``sampling_ratio=0``), like mmcv's ``RoIAlign`` in the HBB HOD-Net. Levels are assigned
    as in :class:`RotatedRoIExtractor`, from ``sqrt((x2 - x1) (y2 - y1))``.

    Args:
        strides: Strides of the pyramid levels used, finest first.
        output_size: Side of the pooled grid.
        sampling_ratio: Bilinear samples per bin along each axis (``0``: adaptive).
        finest_scale: RoI scale mapped to the finest level (HOD-Net: 16).
    """

    def __init__(
        self,
        strides: Sequence[int] = (4, 8, 16, 32),
        output_size: int = 7,
        sampling_ratio: int = 0,
        finest_scale: float = 16.0,
    ) -> None:
        """Store the configuration.

        Args:
            strides: Strides of the pyramid levels used, finest first.
            output_size: Side of the pooled grid.
            sampling_ratio: Bilinear samples per bin along each axis (``0``: adaptive).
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
            rois: ``(K, 5)`` RoIs ``(batch_index, x1, y1, x2, y2)``.

        Returns:
            ``(K,)`` int64 level indices in ``[0, len(strides) - 1]``.
        """
        scale = torch.sqrt((rois[:, 3] - rois[:, 1]) * (rois[:, 4] - rois[:, 2]))
        level = torch.floor(torch.log2(scale / self.finest_scale + 1e-6))
        return level.clamp(0, len(self.strides) - 1).long()

    def forward(self, features: Sequence[torch.Tensor], rois: torch.Tensor) -> torch.Tensor:
        """Pool the RoI features.

        Args:
            features: Pyramid levels of shape ``(B, C, H_l, W_l)``, finest first; only the
                first ``len(strides)`` are used.
            rois: ``(K, 5)`` RoIs ``(batch_index, x1, y1, x2, y2)`` in input pixels.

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
            out[index] = roi_align(
                features[level],
                rois[index],
                self.output_size,
                spatial_scale=1.0 / stride,
                sampling_ratio=self.sampling_ratio,
                aligned=True,
            )
        return out


def multiclass_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    score_thr: float,
    iou_threshold: float,
    max_num: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-class NMS over class-specific horizontal boxes (``lib_mmdet``, ``large=True``).

    Every (box, class) pair with a score above ``score_thr`` is a candidate, enumerated box by
    box then class by class; candidates are suppressed by higher-scoring candidates of the
    same class with mmcv's ``batched_nms`` (:func:`eosgg.ops.hbb.batched_nms_offset`).

    Args:
        boxes: ``(N, 4 C)`` boxes ``(x1, y1, x2, y2)`` of each of the ``C`` classes.
        scores: ``(N, C + 1)`` class probabilities, background first.
        score_thr: Minimum score (exclusive).
        iou_threshold: IoU threshold of the suppression.
        max_num: Detections kept (``0`` keeps all).

    Returns:
        ``(boxes, scores, labels, box_index, boxes_per_class)`` of the kept detections,
        sorted by decreasing score: ``(M, 4)`` boxes, ``(M,)`` scores, ``(M,)`` int64 labels
        in ``1 .. C``, ``(M,)`` int64 row indices into ``boxes`` and ``(M, C + 1, 4)`` boxes of
        every class of that row (column 0 repeats class 1).
    """
    num, num_classes = scores.shape[0], scores.shape[1] - 1
    per_class = boxes.reshape(num, num_classes, 4)
    fg = scores[:, 1:].reshape(-1)
    candidates = (fg > score_thr).nonzero().flatten()
    box_index = candidates // num_classes
    labels = candidates % num_classes + 1
    cand_boxes, cand_scores = per_class.reshape(-1, 4)[candidates], fg[candidates]
    keep = batched_nms_offset(cand_boxes, cand_scores, labels - 1, iou_threshold)
    if max_num > 0:
        keep = keep[:max_num]
    full = torch.cat([per_class[:, :1], per_class], dim=1)
    return (
        cand_boxes[keep],
        cand_scores[keep],
        labels[keep],
        box_index[keep],
        full[box_index[keep]],
    )


class StandardRoIHead(nn.Module):
    """Second stage of Faster R-CNN: refine and classify horizontal proposals.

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
        coder: DeltaXYWHBBoxCoder | None = None,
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
        self.extractor = RoIExtractor(strides, roi_size, finest_scale=finest_scale)
        self.bbox_head = BBoxHead(in_channels, roi_size, fc_channels, num_classes)
        self.coder = coder or DeltaXYWHBBoxCoder(stds=(0.1, 0.1, 0.2, 0.2))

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
            rois: ``(K, 5)`` RoIs ``(batch_index, x1, y1, x2, y2)``.

        Returns:
            ``(class_logits, deltas)`` of shapes ``(K, num_classes + 1)`` and
            ``(K, 4 num_classes)``.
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
            proposals: Per image, ``(K_i, 4)`` or ``(K_i, 5)`` proposals (a fifth column of
                scores is ignored).
            image_sizes: Per image, ``(H, W)`` the refined boxes are clamped to.
            config: Detection filtering; defaults to :data:`HBB_ROI_TEST`.

        Returns:
            Per image, the detections (with ``boxes_per_class``) sorted by decreasing score.
        """
        config = config or HBB_ROI_TEST
        rois = torch.cat(
            [
                torch.cat([p.new_full((len(p), 1), i), p[:, :4]], dim=1)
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
            kept, scores, labels, index, per_class = multiclass_nms(
                boxes,
                F.softmax(logit, dim=-1),
                config.score_thr,
                config.iou_threshold,
                config.max_per_img,
            )
            results.append(Detections(kept, scores, labels, logit[index], index, per_class))
        return results
