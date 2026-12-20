"""Region proposal networks of the HOD-Net detectors, inference path.

Both heads apply a shared 3x3 convolution with ReLU, then 1x1 convolutions giving one sigmoid
objectness score and the box deltas of every anchor. Proposals are decoded from the best
``nms_pre`` anchors of every level and filtered with an NMS run separately per level.

- :class:`RPNHead` (HBB detector, Faster R-CNN): four :class:`DeltaXYWHBBoxCoder` deltas per
  anchor, horizontal proposals; a port of mmdet's ``RPNHead``.
- :class:`OrientedRPNHead` (OBB detector, Oriented R-CNN): six midpoint-offset deltas per
  anchor, oriented proposals filtered on their enclosing horizontal boxes; a port of
  mmrotate's ``OrientedRPNHead``.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torchvision.ops import batched_nms

from eosgg.models.detectors.anchors import AnchorGenerator
from eosgg.models.detectors.coders import DeltaXYWHBBoxCoder, MidpointOffsetCoder
from eosgg.ops.hbb import batched_nms_offset
from eosgg.ops.obb import obb2hbb

__all__ = ["HBB_RPN_TEST", "OrientedRPNHead", "RPNHead", "RPNTestConfig"]


@dataclass(frozen=True)
class RPNTestConfig:
    """Proposal selection at inference.

    Attributes:
        nms_pre: Highest-scoring anchors kept per level before NMS (``0`` keeps all).
        max_per_img: Proposals kept per image after NMS.
        iou_threshold: IoU above which a proposal's enclosing horizontal box suppresses
            lower-scoring ones of the same level.
        min_box_size: Proposals with a side below this many pixels are dropped (``0``
            disables the filter).
    """

    nms_pre: int = 2000
    max_per_img: int = 2000
    iou_threshold: float = 0.8
    min_box_size: float = 0.0


# Proposal selection of the HBB HOD-Net (``configs/RSHBB``).
HBB_RPN_TEST = RPNTestConfig(nms_pre=1000, max_per_img=1000, iou_threshold=0.7)


class _RPNBase(nn.Module, ABC):
    """Convolutions, anchors and batching shared by the RPN heads.

    Args:
        in_channels: Channels of the pyramid levels.
        feat_channels: Channels of the shared convolution.
        anchor_generator: Anchor grids; the default is the HOD-Net configuration.
        delta_dim: Box deltas per anchor.
    """

    # Proposal selection used when ``predict`` gets no config.
    default_test: ClassVar[RPNTestConfig] = RPNTestConfig()

    def __init__(
        self,
        in_channels: int,
        feat_channels: int,
        anchor_generator: AnchorGenerator | None,
        delta_dim: int,
    ) -> None:
        """Build the convolutions with mmdet's initialisation.

        Args:
            in_channels: Channels of the pyramid levels.
            feat_channels: Channels of the shared convolution.
            anchor_generator: Anchor grids; the default is the HOD-Net configuration.
            delta_dim: Box deltas per anchor.
        """
        super().__init__()
        self.anchor_generator = anchor_generator or AnchorGenerator()
        self.delta_dim = delta_dim
        anchors = self.anchor_generator.num_anchors
        self.rpn_conv = nn.Conv2d(in_channels, feat_channels, 3, padding=1)
        self.rpn_cls = nn.Conv2d(feat_channels, anchors, 1)
        self.rpn_reg = nn.Conv2d(feat_channels, anchors * delta_dim, 1)
        for conv in (self.rpn_conv, self.rpn_cls, self.rpn_reg):
            nn.init.normal_(conv.weight, std=0.01)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(
        self, features: Sequence[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Predict objectness logits and deltas on every level.

        Args:
            features: Pyramid levels of shape ``(B, C, H_l, W_l)``, finest first.

        Returns:
            ``(logits, deltas)``: per level, objectness logits of shape ``(B, A, H_l, W_l)``
            and deltas of shape ``(B, D A, H_l, W_l)`` (``D = delta_dim`` per anchor,
            anchor-major).
        """
        logits, deltas = [], []
        for feature in features:
            x = F.relu(self.rpn_conv(feature))
            logits.append(self.rpn_cls(x))
            deltas.append(self.rpn_reg(x))
        return logits, deltas

    def anchors(self, logits: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Anchors matching the head outputs.

        Args:
            logits: Objectness logits of each level, shape ``(B, A, H_l, W_l)``.

        Returns:
            Per level, ``(H_l * W_l * A, 4)`` horizontal anchors ``(x1, y1, x2, y2)``.
        """
        sizes = [(int(t.shape[-2]), int(t.shape[-1])) for t in logits]
        return self.anchor_generator.grid_anchors(sizes, device=logits[0].device)

    @torch.no_grad()
    def predict(
        self,
        features: Sequence[torch.Tensor],
        config: RPNTestConfig | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> list[torch.Tensor]:
        """Proposals of every image of the batch.

        Args:
            features: Pyramid levels of shape ``(B, C, H_l, W_l)``, finest first.
            config: Proposal selection; defaults to the head's ``default_test``.
            image_size: ``(H, W)`` that horizontal proposals are clamped to (mmdet's
                ``img_shape``, shared by the batch); ``None`` disables the clamp. Oriented
                proposals are never clamped.

        Returns:
            Per image, ``(K, B + 1)`` proposals: boxes in input pixels (``B = 4`` columns
            ``(x1, y1, x2, y2)`` for :class:`RPNHead`, ``B = 5`` le90 columns
            ``(cx, cy, w, h, angle)`` for :class:`OrientedRPNHead`) then the sigmoid
            objectness, sorted by decreasing score, ``K <= max_per_img``.
        """
        logits, deltas = self(features)
        return self.proposals(logits, deltas, config, image_size)

    @torch.no_grad()
    def proposals(
        self,
        logits: Sequence[torch.Tensor],
        deltas: Sequence[torch.Tensor],
        config: RPNTestConfig | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> list[torch.Tensor]:
        """Decode and filter proposals from head outputs.

        Args:
            logits: Per level, objectness logits of shape ``(B, A, H_l, W_l)``.
            deltas: Per level, deltas of shape ``(B, D A, H_l, W_l)``.
            config: Proposal selection; defaults to the head's ``default_test``.
            image_size: ``(H, W)`` that horizontal proposals are clamped to, or ``None``.

        Returns:
            Per image, proposals as in :meth:`predict`, sorted by decreasing score.
        """
        config = config or self.default_test
        anchors = self.anchors(logits)
        return [
            self._image_proposals(
                [lvl[i] for lvl in logits],
                [lvl[i] for lvl in deltas],
                anchors,
                config,
                image_size,
            )
            for i in range(logits[0].shape[0])
        ]

    @abstractmethod
    def _image_proposals(
        self,
        logits: Sequence[torch.Tensor],
        deltas: Sequence[torch.Tensor],
        anchors: Sequence[torch.Tensor],
        config: RPNTestConfig,
        image_size: tuple[int, int] | None,
    ) -> torch.Tensor:
        """Proposals of one image.

        Args:
            logits: Per level, ``(A, H_l, W_l)`` objectness logits.
            deltas: Per level, ``(D A, H_l, W_l)`` deltas.
            anchors: Per level, ``(H_l * W_l * A, 4)`` anchors.
            config: Proposal selection.
            image_size: ``(H, W)`` to clamp horizontal proposals to, or ``None``.

        Returns:
            ``(K, B + 1)`` proposals (boxes then score).
        """

    def _top_anchors(
        self,
        logits: Sequence[torch.Tensor],
        deltas: Sequence[torch.Tensor],
        anchors: Sequence[torch.Tensor],
        nms_pre: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keep the ``nms_pre`` highest-scoring anchors of every level.

        Args:
            logits: Per level, ``(A, H_l, W_l)`` objectness logits.
            deltas: Per level, ``(D A, H_l, W_l)`` deltas.
            anchors: Per level, ``(H_l * W_l * A, 4)`` anchors.
            nms_pre: Anchors kept per level (``0`` keeps all).

        Returns:
            ``(scores, deltas, anchors, levels)`` of the kept anchors, levels concatenated in
            order: ``(M,)`` sigmoid scores, ``(M, D)`` deltas, ``(M, 4)`` anchors and ``(M,)``
            int64 level indices.
        """
        scores_l, deltas_l, anchors_l, levels_l = [], [], [], []
        for level, (logit, delta, anchor) in enumerate(zip(logits, deltas, anchors, strict=True)):
            scores = logit.permute(1, 2, 0).reshape(-1).sigmoid()
            delta = delta.permute(1, 2, 0).reshape(-1, self.delta_dim)
            if 0 < nms_pre < scores.numel():
                scores, order = scores.sort(descending=True, stable=True)
                scores, order = scores[:nms_pre], order[:nms_pre]
                delta, anchor = delta[order], anchor[order]
            scores_l.append(scores)
            deltas_l.append(delta)
            anchors_l.append(anchor)
            levels_l.append(torch.full_like(scores, level, dtype=torch.long))
        return (
            torch.cat(scores_l),
            torch.cat(deltas_l),
            torch.cat(anchors_l),
            torch.cat(levels_l),
        )


class RPNHead(_RPNBase):
    """Horizontal RPN head (Faster R-CNN) producing horizontal proposals.

    Proposals are clamped to the image, boxes without a positive width and height are
    dropped (mmdet's ``min_bbox_size`` filter is strict, so ``min_box_size = 0`` still drops
    empty boxes), and the NMS reproduces mmcv's per-level ``batched_nms``.

    Args:
        in_channels: Channels of the pyramid levels.
        feat_channels: Channels of the shared convolution.
        anchor_generator: Anchor grids; the default is the HOD-Net configuration.
        coder: Box coder; the default has unit standard deviations, as in HOD-Net.
    """

    default_test: ClassVar[RPNTestConfig] = HBB_RPN_TEST

    def __init__(
        self,
        in_channels: int = 256,
        feat_channels: int = 256,
        anchor_generator: AnchorGenerator | None = None,
        coder: DeltaXYWHBBoxCoder | None = None,
    ) -> None:
        """Build the convolutions.

        Args:
            in_channels: Channels of the pyramid levels.
            feat_channels: Channels of the shared convolution.
            anchor_generator: Anchor grids; the default is the HOD-Net configuration.
            coder: Box coder; the default has unit standard deviations.
        """
        super().__init__(in_channels, feat_channels, anchor_generator, delta_dim=4)
        self.coder = coder or DeltaXYWHBBoxCoder()

    def _image_proposals(
        self,
        logits: Sequence[torch.Tensor],
        deltas: Sequence[torch.Tensor],
        anchors: Sequence[torch.Tensor],
        config: RPNTestConfig,
        image_size: tuple[int, int] | None,
    ) -> torch.Tensor:
        """Proposals of one image.

        Args:
            logits: Per level, ``(A, H_l, W_l)`` objectness logits.
            deltas: Per level, ``(4A, H_l, W_l)`` deltas.
            anchors: Per level, ``(H_l * W_l * A, 4)`` anchors.
            config: Proposal selection.
            image_size: ``(H, W)`` to clamp the proposals to, or ``None``.

        Returns:
            ``(K, 5)`` proposals ``(x1, y1, x2, y2, score)``.
        """
        scores, delta, anchor, levels = self._top_anchors(logits, deltas, anchors, config.nms_pre)
        boxes = self.coder.decode(anchor, delta, max_shape=image_size)
        wh = boxes[:, 2:] - boxes[:, :2]
        keep = (wh > config.min_box_size).all(dim=1)
        boxes, scores, levels = boxes[keep], scores[keep], levels[keep]
        if boxes.numel() == 0:
            return boxes.new_zeros(0, 5)
        keep = batched_nms_offset(boxes, scores, levels, config.iou_threshold)
        keep = keep[: config.max_per_img]
        return torch.cat([boxes[keep], scores[keep, None]], dim=1)


class OrientedRPNHead(_RPNBase):
    """Oriented RPN head producing oriented proposals from horizontal anchors.

    Args:
        in_channels: Channels of the pyramid levels.
        feat_channels: Channels of the shared convolution.
        anchor_generator: Anchor grids; the default is the HOD-Net configuration.
        coder: Box coder; the default is the HOD-Net configuration.
    """

    def __init__(
        self,
        in_channels: int = 256,
        feat_channels: int = 256,
        anchor_generator: AnchorGenerator | None = None,
        coder: MidpointOffsetCoder | None = None,
    ) -> None:
        """Build the convolutions.

        Args:
            in_channels: Channels of the pyramid levels.
            feat_channels: Channels of the shared convolution.
            anchor_generator: Anchor grids; the default is the HOD-Net configuration.
            coder: Box coder; the default is the HOD-Net configuration.
        """
        super().__init__(in_channels, feat_channels, anchor_generator, delta_dim=6)
        self.coder = coder or MidpointOffsetCoder()

    def _image_proposals(
        self,
        logits: Sequence[torch.Tensor],
        deltas: Sequence[torch.Tensor],
        anchors: Sequence[torch.Tensor],
        config: RPNTestConfig,
        image_size: tuple[int, int] | None,
    ) -> torch.Tensor:
        """Proposals of one image.

        Args:
            logits: Per level, ``(A, H_l, W_l)`` objectness logits.
            deltas: Per level, ``(6A, H_l, W_l)`` deltas.
            anchors: Per level, ``(H_l * W_l * A, 4)`` anchors.
            config: Proposal selection.
            image_size: Ignored (oriented proposals are not clamped).

        Returns:
            ``(K, 6)`` proposals ``(cx, cy, w, h, angle, score)``.
        """
        scores, delta, anchor, levels = self._top_anchors(logits, deltas, anchors, config.nms_pre)
        boxes = self.coder.decode(anchor, delta)
        if config.min_box_size > 0:
            keep = (boxes[:, 2] >= config.min_box_size) & (boxes[:, 3] >= config.min_box_size)
            boxes, scores, levels = boxes[keep], scores[keep], levels[keep]
        if boxes.numel() == 0:
            return boxes.new_zeros(0, 6)
        keep = batched_nms(obb2hbb(boxes), scores, levels, config.iou_threshold)
        keep = keep[: config.max_per_img]
        return torch.cat([boxes[keep], scores[keep, None]], dim=1)
