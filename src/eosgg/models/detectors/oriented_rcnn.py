"""Oriented R-CNN detector: Swin backbone, FPN, oriented RPN and oriented RoI head.

One branch of the OBB HOD-Net (the STAR toolkit's oriented detector) is an Oriented R-CNN
with a Swin-L backbone; :func:`hodnet_branch` builds it with the published configuration.
Weights of the published checkpoints load with
:func:`eosgg.models.convert.load_hodnet_branch`. Preprocessing and batching are those of
:class:`eosgg.models.detectors.two_stage.TwoStageDetector`.
"""

from dataclasses import dataclass, field

from eosgg.models.backbones.swin import SwinConfig
from eosgg.models.detectors.roi_head import OrientedRoIHead, RoITestConfig
from eosgg.models.detectors.rpn import OrientedRPNHead, RPNTestConfig
from eosgg.models.detectors.two_stage import IMAGENET_MEAN, IMAGENET_STD, TwoStageDetector

__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "OrientedRCNN", "OrientedRCNNConfig", "hodnet_branch"]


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


class OrientedRCNN(TwoStageDetector):
    """Two-stage oriented object detector; detections are le90 boxes.

    Args:
        config: Architecture and inference settings; the default is a HOD-Net branch.
    """

    config: OrientedRCNNConfig
    rpn_head: OrientedRPNHead
    roi_head: OrientedRoIHead

    def __init__(self, config: OrientedRCNNConfig | None = None) -> None:
        """Build the detector.

        Args:
            config: Architecture and inference settings; the default is a HOD-Net branch.
        """
        config = config or OrientedRCNNConfig()
        super().__init__(config, "obb")
        self.rpn_head = OrientedRPNHead(config.fpn_channels, config.fpn_channels)
        self.roi_head = OrientedRoIHead(
            config.fpn_channels,
            config.num_classes,
            config.roi_fc_channels,
            finest_scale=config.finest_scale,
        )


def hodnet_branch(num_classes: int = 48) -> OrientedRCNN:
    """One branch of the OBB HOD-Net: Swin-L Oriented R-CNN with the STAR toolkit settings.

    Args:
        num_classes: Object classes, without the background (STAR: 48).

    Returns:
        Randomly initialised detector in eval mode.
    """
    return OrientedRCNN(OrientedRCNNConfig(num_classes=num_classes)).eval()
