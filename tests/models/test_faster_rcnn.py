"""Tests for the assembled Faster R-CNN (HBB HOD-Net branch) and its conversion."""

import torch
from tests.models import detector_fixture as fx

from eosgg.models.backbones import SwinConfig
from eosgg.models.convert import box_type_of, build_detector, infer_config
from eosgg.models.detectors.faster_rcnn import FasterRCNN, FasterRCNNConfig
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN, OrientedRCNNConfig
from eosgg.models.detectors.roi_head import HBB_ROI_TEST
from eosgg.models.detectors.rpn import HBB_RPN_TEST


def _tiny_config() -> FasterRCNNConfig:
    swin = fx.config("swin")
    return FasterRCNNConfig(
        num_classes=5,
        backbone=SwinConfig(
            embed_dim=swin["embed_dims"],
            depths=tuple(swin["depths"]),
            num_heads=tuple(swin["num_heads"]),
            drop_path_rate=0.0,
        ),
        fpn_channels=16,
        roi_fc_channels=32,
    )


def test_defaults_are_the_hbb_hodnet_settings() -> None:
    config = FasterRCNNConfig()
    assert config.rpn_test == HBB_RPN_TEST
    assert (HBB_RPN_TEST.nms_pre, HBB_RPN_TEST.max_per_img, HBB_RPN_TEST.iou_threshold) == (
        1000,
        1000,
        0.7,
    )
    assert config.roi_test == HBB_ROI_TEST
    assert (HBB_ROI_TEST.score_thr, HBB_ROI_TEST.iou_threshold, HBB_ROI_TEST.max_per_img) == (
        0.05,
        0.5,
        100,
    )


def test_detect_returns_horizontal_boxes_with_per_class_boxes() -> None:
    torch.manual_seed(0)
    model = FasterRCNN(_tiny_config()).eval()
    with torch.no_grad():
        model.roi_head.bbox_head.fc_cls.weight.mul_(100)  # confident classes pass the threshold
    det = model.detect([torch.randint(0, 255, (3, 90, 120)), torch.randint(0, 255, (3, 64, 64))])
    assert model.box_type == "hbb"
    for d, (h, w) in zip(det, [(90, 120), (64, 64)], strict=True):
        assert d.boxes.shape[1] == 4
        assert d.boxes_per_class is not None
        assert d.boxes_per_class.shape == (len(d), 6, 4)
        assert (d.boxes[:, 0::2] <= w).all() and (d.boxes[:, 1::2] <= h).all()


def test_build_detector_reads_the_box_type() -> None:
    hbb = FasterRCNN(_tiny_config())
    state = hbb.state_dict()
    assert box_type_of(state) == "hbb"
    assert isinstance(infer_config(state), FasterRCNNConfig)
    rebuilt = build_detector(state)
    assert isinstance(rebuilt, FasterRCNN)
    assert rebuilt.roi_head.num_classes == 5

    obb_config = OrientedRCNNConfig(
        num_classes=5, backbone=_tiny_config().backbone, fpn_channels=16, roi_fc_channels=32
    )
    obb_state = OrientedRCNN(obb_config).state_dict()
    assert box_type_of(obb_state) == "obb"
    assert isinstance(build_detector(obb_state), OrientedRCNN)
