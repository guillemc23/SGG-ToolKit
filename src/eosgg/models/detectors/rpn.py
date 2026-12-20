"""Oriented region proposal network (Oriented R-CNN), inference path.

A port of mmrotate's ``OrientedRPNHead``: a shared 3x3 convolution with ReLU, then 1x1
convolutions giving one sigmoid objectness score and six midpoint-offset deltas per anchor.
Proposals are decoded from the best ``nms_pre`` anchors of every level and filtered with a
horizontal NMS on their enclosing boxes, separately per level.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torchvision.ops import batched_nms

from eosgg.models.detectors.anchors import AnchorGenerator
from eosgg.models.detectors.coders import MidpointOffsetCoder
from eosgg.ops.obb import obb2hbb

__all__ = ["OrientedRPNHead", "RPNTestConfig"]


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


class OrientedRPNHead(nn.Module):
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
        super().__init__()
        self.anchor_generator = anchor_generator or AnchorGenerator()
        self.coder = coder or MidpointOffsetCoder()
        anchors = self.anchor_generator.num_anchors
        self.rpn_conv = nn.Conv2d(in_channels, feat_channels, 3, padding=1)
        self.rpn_cls = nn.Conv2d(feat_channels, anchors, 1)
        self.rpn_reg = nn.Conv2d(feat_channels, anchors * 6, 1)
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
            and deltas of shape ``(B, 6A, H_l, W_l)`` (six per anchor, anchor-major).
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
    ) -> list[torch.Tensor]:
        """Proposals of every image of the batch.

        Args:
            features: Pyramid levels of shape ``(B, C, H_l, W_l)``, finest first.
            config: Proposal selection; defaults to :class:`RPNTestConfig`.

        Returns:
            Per image, ``(K, 6)`` proposals ``(cx, cy, w, h, angle, score)`` (le90 boxes in
            input pixels, sigmoid objectness), sorted by decreasing score, ``K <=
            max_per_img``.
        """
        logits, deltas = self(features)
        return self.proposals(logits, deltas, config)

    @torch.no_grad()
    def proposals(
        self,
        logits: Sequence[torch.Tensor],
        deltas: Sequence[torch.Tensor],
        config: RPNTestConfig | None = None,
    ) -> list[torch.Tensor]:
        """Decode and filter proposals from head outputs.

        Args:
            logits: Per level, objectness logits of shape ``(B, A, H_l, W_l)``.
            deltas: Per level, deltas of shape ``(B, 6A, H_l, W_l)``.
            config: Proposal selection; defaults to :class:`RPNTestConfig`.

        Returns:
            Per image, ``(K, 6)`` proposals ``(cx, cy, w, h, angle, score)``, sorted by
            decreasing score.
        """
        config = config or RPNTestConfig()
        anchors = self.anchors(logits)
        return [
            self._image_proposals(
                [lvl[i] for lvl in logits], [lvl[i] for lvl in deltas], anchors, config
            )
            for i in range(logits[0].shape[0])
        ]

    def _image_proposals(
        self,
        logits: Sequence[torch.Tensor],
        deltas: Sequence[torch.Tensor],
        anchors: Sequence[torch.Tensor],
        config: RPNTestConfig,
    ) -> torch.Tensor:
        """Proposals of one image.

        Args:
            logits: Per level, ``(A, H_l, W_l)`` objectness logits.
            deltas: Per level, ``(6A, H_l, W_l)`` deltas.
            anchors: Per level, ``(H_l * W_l * A, 4)`` anchors.
            config: Proposal selection.

        Returns:
            ``(K, 6)`` proposals ``(cx, cy, w, h, angle, score)``.
        """
        scores_l, deltas_l, anchors_l, levels_l = [], [], [], []
        for level, (logit, delta, anchor) in enumerate(zip(logits, deltas, anchors, strict=True)):
            scores = logit.permute(1, 2, 0).reshape(-1).sigmoid()
            delta = delta.permute(1, 2, 0).reshape(-1, 6)
            if 0 < config.nms_pre < scores.numel():
                scores, order = scores.sort(descending=True, stable=True)
                scores, order = scores[: config.nms_pre], order[: config.nms_pre]
                delta, anchor = delta[order], anchor[order]
            scores_l.append(scores)
            deltas_l.append(delta)
            anchors_l.append(anchor)
            levels_l.append(torch.full_like(scores, level, dtype=torch.long))
        scores = torch.cat(scores_l)
        levels = torch.cat(levels_l)
        boxes = self.coder.decode(torch.cat(anchors_l), torch.cat(deltas_l))
        if config.min_box_size > 0:
            keep = (boxes[:, 2] >= config.min_box_size) & (boxes[:, 3] >= config.min_box_size)
            boxes, scores, levels = boxes[keep], scores[keep], levels[keep]
        if boxes.numel() == 0:
            return boxes.new_zeros(0, 6)
        keep = batched_nms(obb2hbb(boxes), scores, levels, config.iou_threshold)
        keep = keep[: config.max_per_img]
        return torch.cat([boxes[keep], scores[keep, None]], dim=1)
