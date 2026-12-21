"""Faster R-CNN detector: Swin backbone, FPN, horizontal RPN and horizontal RoI head.

One branch of the HBB HOD-Net (the STAR toolkit's horizontal-box detector,
``configs/RSHBB``) is a Faster R-CNN with a Swin-L backbone and a class-specific box
regressor; :func:`hbb_branch` builds it with the published configuration. Its detections
carry the box of every class (``Detections.boxes_per_class``), which the HBB relation head
uses. Preprocessing and batching are those of
:class:`eosgg.models.detectors.two_stage.TwoStageDetector`.
"""

from dataclasses import dataclass, field

from eosgg.models.backbones.swin import SwinConfig
from eosgg.models.detectors.roi_head import HBB_ROI_TEST, RoITestConfig, StandardRoIHead
from eosgg.models.detectors.rpn import HBB_RPN_TEST, RPNHead, RPNTestConfig
from eosgg.models.detectors.two_stage import IMAGENET_MEAN, IMAGENET_STD, TwoStageDetector

__all__ = ["FasterRCNN", "FasterRCNNConfig", "hbb_branch"]


@dataclass(frozen=True)
class FasterRCNNConfig:
    """Architecture and inference settings of a Faster R-CNN.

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
    rpn_test: RPNTestConfig = HBB_RPN_TEST
    roi_test: RoITestConfig = HBB_ROI_TEST
    pixel_mean: tuple[float, float, float] = IMAGENET_MEAN
    pixel_std: tuple[float, float, float] = IMAGENET_STD
    size_divisor: int = 32


class FasterRCNN(TwoStageDetector):
    """Two-stage horizontal-box detector; detections are ``(x1, y1, x2, y2)`` boxes.

    Args:
        config: Architecture and inference settings; the default is an HBB HOD-Net branch.
    """

    config: FasterRCNNConfig
    rpn_head: RPNHead
    roi_head: StandardRoIHead

    def __init__(self, config: FasterRCNNConfig | None = None) -> None:
        """Build the detector.

        Args:
            config: Architecture and inference settings; the default is an HBB HOD-Net
                branch.
        """
        config = config or FasterRCNNConfig()
        super().__init__(config, "hbb")
        self.rpn_head = RPNHead(config.fpn_channels, config.fpn_channels)
        self.roi_head = StandardRoIHead(
            config.fpn_channels,
            config.num_classes,
            config.roi_fc_channels,
            finest_scale=config.finest_scale,
        )


def hbb_branch(num_classes: int = 48) -> FasterRCNN:
    """One branch of the HBB HOD-Net: Swin-L Faster R-CNN with the STAR toolkit settings.

    Args:
        num_classes: Object classes, without the background (STAR: 48).

    Returns:
        Randomly initialised detector in eval mode.
    """
    return FasterRCNN(FasterRCNNConfig(num_classes=num_classes)).eval()
