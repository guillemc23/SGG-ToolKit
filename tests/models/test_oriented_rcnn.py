"""Tests for the assembled Oriented R-CNN and checkpoint conversion."""

from pathlib import Path

import pytest
import torch
from tests.models import detector_fixture as fx

from eosgg.models.backbones import SwinConfig
from eosgg.models.convert import convert_oriented_rcnn, load_hodnet_branch
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN, OrientedRCNNConfig


def _tiny_config() -> OrientedRCNNConfig:
    swin = fx.config("swin")
    return OrientedRCNNConfig(
        num_classes=fx.config("roi")["bbox_head"]["num_classes"],
        backbone=SwinConfig(
            embed_dim=swin["embed_dims"],
            depths=tuple(swin["depths"]),
            num_heads=tuple(swin["num_heads"]),
            drop_path_rate=0.0,
        ),
        fpn_channels=fx.config("fpn")["out_channels"],
        roi_fc_channels=fx.config("roi")["bbox_head"]["fc_out_channels"],
        rpn_test=fx.rpn_test_config(),
        roi_test=fx.roi_test_config(),
    )


def _mmdet_state(suffix: str = "") -> dict[str, torch.Tensor]:
    state = {}
    for component, prefix in (
        ("swin", "backbone"),
        ("fpn", "neck"),
        ("rpn", "rpn_head"),
        ("roi", "roi_head"),
    ):
        state.update({f"{prefix}{suffix}.{k}": v for k, v in fx.state_dict(component).items()})
    return state


def test_assembled_detector_matches_parts() -> None:
    model = OrientedRCNN(_tiny_config()).eval()
    model.load_state_dict(convert_oriented_rcnn(_mmdet_state()))
    batch = fx.pixels_to_input(fx.load()["swin/main/pixels"])
    detections = model.predict(batch, [(256, 288)] * 2)
    data = fx.load()
    for i, det in enumerate(detections):
        assert len(det) == len(data[f"roi/dets{i}"])
        torch.testing.assert_close(det.labels, data[f"roi/labels{i}"] + 1)


def test_second_branch_prefix() -> None:
    model = OrientedRCNN(_tiny_config())
    model.load_state_dict(convert_oriented_rcnn(_mmdet_state("_d2"), branch="_d2"))
    with pytest.raises(KeyError, match=r"no 'backbone_d2\.' entries"):
        convert_oriented_rcnn(_mmdet_state(), branch="_d2")


def test_preprocess_normalises_and_pads() -> None:
    model = OrientedRCNN(_tiny_config())
    images = [torch.full((3, 40, 70), 255, dtype=torch.uint8), torch.zeros(3, 33, 20)]
    batch, sizes = model.preprocess(images)
    assert sizes == [(40, 70), (33, 20)]
    assert batch.shape == (2, 3, 64, 96)
    mean = torch.tensor(model.config.pixel_mean)
    std = torch.tensor(model.config.pixel_std)
    torch.testing.assert_close(batch[0, :, 0, 0], (255 - mean) / std)
    torch.testing.assert_close(batch[1, :, 0, 0], -mean / std)
    assert batch[0, :, 40:].abs().sum() == 0 and batch[1, :, :, 20:].abs().sum() == 0


def test_detect_runs_end_to_end() -> None:
    model = OrientedRCNN(_tiny_config()).eval()
    model.load_state_dict(convert_oriented_rcnn(_mmdet_state()))
    detections = model.detect([torch.randint(0, 256, (3, 100, 130), dtype=torch.uint8)])
    det = detections[0]
    assert det.boxes.shape[1] == 5 and det.class_logits.shape[1] == 6
    if len(det):
        assert det.boxes[:, 0].max() <= 129 and det.boxes[:, 1].max() <= 99


def test_load_hodnet_branch_validates_arguments(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.pth"
    torch.save({"state_dict": _mmdet_state(), "meta": {"CLASSES": ("a", "b", "c", "d", "e")}}, path)
    with pytest.raises(ValueError, match="branch must be one of"):
        load_hodnet_branch(path, branch="_d4")
    with pytest.raises(ValueError, match="do not match"):
        load_hodnet_branch(path, class_names=["a", "b"])
