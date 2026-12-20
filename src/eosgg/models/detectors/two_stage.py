"""Two-stage detectors of HOD-Net: Swin backbone, FPN, RPN and RoI head.

HOD-Net, the STAR toolkit's detector, has an oriented-box version (Oriented R-CNN, see
:mod:`eosgg.models.detectors.oriented_rcnn`) and a horizontal-box version (Faster R-CNN, see
:mod:`eosgg.models.detectors.faster_rcnn`). Both share the Swin-L backbone, the FPN, the
image normalisation and the batching implemented here.

Images enter as RGB pixel values in ``[0, 255]``; the detector normalises them with the
ImageNet statistics and pads them at the bottom and right to a multiple of 32, as the legacy
pipeline did (padding is zero after normalisation).
"""

from collections.abc import Sequence
from typing import Literal, Protocol

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.models.backbones.swin import SwinBackbone, SwinConfig
from eosgg.models.detectors.roi_head import (
    Detections,
    OrientedRoIHead,
    RoITestConfig,
    StandardRoIHead,
)
from eosgg.models.detectors.rpn import OrientedRPNHead, RPNHead, RPNTestConfig
from eosgg.models.necks.fpn import FPN

__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "BoxType", "DetectorConfig", "TwoStageDetector"]

IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)

# "obb": le90 oriented boxes (cx, cy, w, h, angle); "hbb": horizontal boxes (x1, y1, x2, y2).
BoxType = Literal["obb", "hbb"]


class DetectorConfig(Protocol):
    """Settings every two-stage detector configuration provides.

    Attributes:
        num_classes: Object classes, without the background.
        backbone: Swin hyper-parameters.
        fpn_channels: Channels of the pyramid levels.
        roi_fc_channels: Width of the RoI head's shared fully connected layers.
        finest_scale: RoI scale mapped to the finest pyramid level.
        rpn_test: Proposal selection at inference.
        roi_test: Detection filtering at inference.
        pixel_mean: Per-channel RGB mean subtracted from the pixels.
        pixel_std: Per-channel RGB standard deviation dividing the pixels.
        size_divisor: Images are padded to a multiple of this size.
    """

    @property
    def num_classes(self) -> int:
        """Object classes, without the background."""

    @property
    def backbone(self) -> SwinConfig:
        """Swin hyper-parameters."""

    @property
    def fpn_channels(self) -> int:
        """Channels of the pyramid levels."""

    @property
    def roi_fc_channels(self) -> int:
        """Width of the RoI head's shared fully connected layers."""

    @property
    def finest_scale(self) -> float:
        """RoI scale mapped to the finest pyramid level."""

    @property
    def rpn_test(self) -> RPNTestConfig:
        """Proposal selection at inference."""

    @property
    def roi_test(self) -> RoITestConfig:
        """Detection filtering at inference."""

    @property
    def pixel_mean(self) -> tuple[float, float, float]:
        """Per-channel RGB mean subtracted from the pixels."""

    @property
    def pixel_std(self) -> tuple[float, float, float]:
        """Per-channel RGB standard deviation dividing the pixels."""

    @property
    def size_divisor(self) -> int:
        """Images are padded to a multiple of this size."""


class TwoStageDetector(nn.Module):
    """Backbone, FPN, RPN and RoI head with HOD-Net's normalisation and padding.

    Subclasses set ``rpn_head`` and ``roi_head``. Submodule names (``backbone``, ``neck``,
    ``rpn_head``, ``roi_head``) match the mmdet checkpoint prefixes.

    Args:
        config: Architecture and inference settings.
        box_type: Box format of the detections.
    """

    pixel_mean: torch.Tensor
    pixel_std: torch.Tensor
    rpn_head: RPNHead | OrientedRPNHead
    roi_head: StandardRoIHead | OrientedRoIHead

    def __init__(self, config: DetectorConfig, box_type: BoxType) -> None:
        """Build the backbone and the FPN.

        Args:
            config: Architecture and inference settings.
            box_type: Box format of the detections.
        """
        super().__init__()
        self.config = config
        self.box_type: BoxType = box_type
        self.backbone = SwinBackbone(config.backbone)
        self.neck = FPN(self.backbone.out_channels, config.fpn_channels)
        self.register_buffer(
            "pixel_mean", torch.tensor(config.pixel_mean).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "pixel_std", torch.tensor(config.pixel_std).view(1, 3, 1, 1), persistent=False
        )

    def preprocess(
        self, images: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Normalise images and pad them into one batch.

        Args:
            images: RGB images of shape ``(3, H_i, W_i)`` with values in ``[0, 255]`` (any
                dtype).

        Returns:
            ``(batch, sizes)``: the normalised batch of shape ``(B, 3, H, W)``, padded with
            zeros at the bottom and right to a multiple of ``size_divisor``, and the
            ``(H_i, W_i)`` of each image.
        """
        divisor = self.config.size_divisor
        sizes = [(int(im.shape[-2]), int(im.shape[-1])) for im in images]
        height = -(-max(h for h, _ in sizes) // divisor) * divisor
        width = -(-max(w for _, w in sizes) // divisor) * divisor
        mean, std = self.pixel_mean, self.pixel_std
        batch = torch.stack(
            [
                F.pad(
                    (im.to(mean.device, torch.float32)[None] - mean) / std,
                    (0, width - w, 0, height - h),
                )[0]
                for im, (h, w) in zip(images, sizes, strict=True)
            ]
        )
        return batch, sizes

    def features(self, batch: torch.Tensor) -> list[torch.Tensor]:
        """Feature pyramid of a normalised batch.

        Args:
            batch: Normalised images of shape ``(B, 3, H, W)``.

        Returns:
            Five pyramid levels of shape ``(B, fpn_channels, H / s, W / s)`` for strides
            ``s = 4, 8, 16, 32, 64`` (rounded up).
        """
        pyramid: list[torch.Tensor] = self.neck(self.backbone(batch))
        return pyramid

    @torch.no_grad()
    def predict(
        self,
        batch: torch.Tensor,
        image_sizes: Sequence[tuple[int, int]],
    ) -> list[Detections]:
        """Detect objects in a normalised, padded batch.

        Horizontal proposals are clamped to each image's own valid size, like mmdet's
        ``img_shape``.

        Args:
            batch: Normalised images of shape ``(B, 3, H, W)``.
            image_sizes: ``(H_i, W_i)`` of the valid region of each image.

        Returns:
            Per image, detections with boxes in that image's pixels.
        """
        pyramid = self.features(batch)
        rpn, config = self.rpn_head, self.config.rpn_test
        if len(set(image_sizes)) == 1:
            proposals = rpn.predict(pyramid, config, image_sizes[0])
        else:
            proposals = [
                rpn.predict([level[i : i + 1] for level in pyramid], config, size)[0]
                for i, size in enumerate(image_sizes)
            ]
        return self.roi_head.predict(pyramid, proposals, image_sizes, self.config.roi_test)

    @torch.no_grad()
    def detect(self, images: Sequence[torch.Tensor]) -> list[Detections]:
        """Detect objects in raw images.

        Args:
            images: RGB images of shape ``(3, H_i, W_i)`` with values in ``[0, 255]``.

        Returns:
            Per image, detections with boxes in that image's pixels.
        """
        batch, sizes = self.preprocess(images)
        return self.predict(batch, sizes)
