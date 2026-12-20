"""Oriented R-CNN detector: Swin backbone, FPN, oriented RPN and oriented RoI head.

One branch of HOD-Net (the STAR toolkit's oriented detector) is an Oriented R-CNN with a
Swin-L backbone; :func:`hodnet_branch` builds it with the published configuration. Weights
of the published checkpoints load with :func:`eosgg.models.convert.load_hodnet_branch`.

Images enter as RGB pixel values in ``[0, 255]``; the detector normalises them with the
ImageNet statistics and pads them at the bottom and right to a multiple of 32, as the legacy
pipeline did (padding is zero after normalisation).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.models.backbones.swin import SwinBackbone, SwinConfig
from eosgg.models.detectors.roi_head import Detections, OrientedRoIHead, RoITestConfig
from eosgg.models.detectors.rpn import OrientedRPNHead, RPNTestConfig
from eosgg.models.necks.fpn import FPN

__all__ = ["OrientedRCNN", "OrientedRCNNConfig", "hodnet_branch"]

IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)


@dataclass(frozen=True)
class OrientedRCNNConfig:
    """Architecture and inference settings of an Oriented R-CNN.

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

    num_classes: int = 48
    backbone: SwinConfig = field(default_factory=SwinConfig)
    fpn_channels: int = 256
    roi_fc_channels: int = 4096
    finest_scale: float = 16.0
    rpn_test: RPNTestConfig = field(default_factory=RPNTestConfig)
    roi_test: RoITestConfig = field(default_factory=RoITestConfig)
    pixel_mean: tuple[float, float, float] = IMAGENET_MEAN
    pixel_std: tuple[float, float, float] = IMAGENET_STD
    size_divisor: int = 32


class OrientedRCNN(nn.Module):
    """Two-stage oriented object detector.

    Submodule names (``backbone``, ``neck``, ``rpn_head``, ``roi_head``) match the mmdet
    checkpoint prefixes.

    Args:
        config: Architecture and inference settings; the default is a HOD-Net branch.
    """

    pixel_mean: torch.Tensor
    pixel_std: torch.Tensor

    def __init__(self, config: OrientedRCNNConfig | None = None) -> None:
        """Build the detector.

        Args:
            config: Architecture and inference settings; the default is a HOD-Net branch.
        """
        super().__init__()
        self.config = config = config or OrientedRCNNConfig()
        self.backbone = SwinBackbone(config.backbone)
        self.neck = FPN(self.backbone.out_channels, config.fpn_channels)
        self.rpn_head = OrientedRPNHead(config.fpn_channels, config.fpn_channels)
        self.roi_head = OrientedRoIHead(
            config.fpn_channels,
            config.num_classes,
            config.roi_fc_channels,
            finest_scale=config.finest_scale,
        )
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

        Args:
            batch: Normalised images of shape ``(B, 3, H, W)``.
            image_sizes: ``(H_i, W_i)`` of the valid region of each image.

        Returns:
            Per image, detections with boxes in that image's pixels.
        """
        pyramid = self.features(batch)
        proposals = self.rpn_head.predict(pyramid, self.config.rpn_test)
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


def hodnet_branch(num_classes: int = 48) -> OrientedRCNN:
    """One branch of HOD-Net: Swin-L Oriented R-CNN with the STAR toolkit settings.

    Args:
        num_classes: Object classes, without the background (STAR: 48).

    Returns:
        Randomly initialised detector in eval mode.
    """
    return OrientedRCNN(OrientedRCNNConfig(num_classes=num_classes)).eval()
