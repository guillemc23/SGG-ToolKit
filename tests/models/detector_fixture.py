"""Access to the legacy detector fixture written by scripts/legacy/dump_detector_fixtures.py."""

from functools import cache
from pathlib import Path
from typing import Any

import torch

from eosgg.models.backbones import SwinBackbone, SwinConfig
from eosgg.models.convert import convert_fpn, convert_roi_head, convert_rpn_head, convert_swin
from eosgg.models.detectors.anchors import AnchorGenerator
from eosgg.models.detectors.roi_head import OrientedRoIHead, RoITestConfig
from eosgg.models.detectors.rpn import OrientedRPNHead, RPNTestConfig
from eosgg.models.necks import FPN

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "detector_parity_v1.pt"
SAMPLE_STRIDE = 7919


@cache
def load() -> dict[str, Any]:
    """Load the fixture once per test session."""
    data: dict[str, Any] = torch.load(FIXTURE, weights_only=True)
    return data


def state_dict(component: str) -> dict[str, torch.Tensor]:
    """mmdet / mmrotate state dict of a component, upcast to float32."""
    raw: dict[str, torch.Tensor] = load()[f"{component}/state_dict"]
    return {k: v.float() if v.is_floating_point() else v for k, v in raw.items()}


def config(component: str) -> dict[str, Any]:
    """Legacy config dict used to build a component."""
    configs: dict[str, dict[str, Any]] = load()["meta/configs"]
    return configs[component]


def pixels_to_input(pixels: torch.Tensor) -> torch.Tensor:
    """Rebuild a network input exactly as the dump script did (2x nearest, (p - 128) / 32)."""
    up = pixels.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    return (up.float() - 128.0) / 32.0


def assert_matches(actual: torch.Tensor, key: str, atol: float, rtol: float = 1e-4) -> None:
    """Compare a tensor with a fixture entry stored whole or as a strided sample."""
    data = load()
    if key in data:
        torch.testing.assert_close(actual, data[key], atol=atol, rtol=rtol)
        return
    shape = tuple(data[f"{key}/shape"].tolist())
    assert tuple(actual.shape) == shape, (tuple(actual.shape), shape)
    expected = data[f"{key}/values"]
    index = (torch.arange(len(expected), dtype=torch.int64) * SAMPLE_STRIDE) % actual.numel()
    torch.testing.assert_close(actual.flatten()[index], expected, atol=atol, rtol=rtol)


def tiny_backbone() -> SwinBackbone:
    """eosgg Swin built like the fixture's mmdet Swin, with its converted weights."""
    cfg = config("swin")
    backbone = SwinBackbone(
        SwinConfig(
            embed_dim=cfg["embed_dims"],
            depths=tuple(cfg["depths"]),
            num_heads=tuple(cfg["num_heads"]),
            window_size=cfg["window_size"],
            drop_path_rate=0.0,
        )
    )
    backbone.load_state_dict(convert_swin(state_dict("swin")))
    return backbone.eval()


def tiny_fpn() -> FPN:
    """eosgg FPN built like the fixture's mmdet FPN, with its converted weights."""
    cfg = config("fpn")
    fpn = FPN(cfg["in_channels"], cfg["out_channels"])
    fpn.load_state_dict(convert_fpn(state_dict("fpn")))
    return fpn.eval()


@cache
def pyramid() -> list[torch.Tensor]:
    """eosgg FPN levels for the fixture's main input (checked against mmdet in test_fpn)."""
    pixels: torch.Tensor = load()["swin/main/pixels"]
    with torch.no_grad():
        levels: list[torch.Tensor] = tiny_fpn()(tiny_backbone()(pixels_to_input(pixels)))
    return levels


def tiny_rpn() -> OrientedRPNHead:
    """eosgg oriented RPN head built like the fixture's, with its converted weights."""
    cfg = config("rpn")
    anchors = cfg["anchor_generator"]
    head = OrientedRPNHead(
        cfg["in_channels"],
        cfg["feat_channels"],
        AnchorGenerator(anchors["strides"], anchors["ratios"], anchors["scales"]),
    )
    head.load_state_dict(convert_rpn_head(state_dict("rpn")))
    return head.eval()


def rpn_test_config() -> RPNTestConfig:
    """The fixture's RPN test configuration."""
    cfg = config("rpn")["test_cfg"]
    return RPNTestConfig(
        nms_pre=cfg["nms_pre"],
        max_per_img=cfg["max_per_img"],
        iou_threshold=cfg["nms"]["iou_threshold"],
        min_box_size=cfg["min_bbox_size"],
    )


@cache
def proposals() -> list[torch.Tensor]:
    """eosgg proposals for the fixture's main input (checked against mmrotate in test_rpn)."""
    return tiny_rpn().predict(pyramid(), rpn_test_config())


def tiny_roi_head() -> OrientedRoIHead:
    """eosgg oriented RoI head built like the fixture's, with its converted weights."""
    cfg = config("roi")
    extractor, head = cfg["bbox_roi_extractor"], cfg["bbox_head"]
    roi_head = OrientedRoIHead(
        in_channels=head["in_channels"],
        num_classes=head["num_classes"],
        fc_channels=head["fc_out_channels"],
        strides=extractor["featmap_strides"],
        roi_size=head["roi_feat_size"],
        finest_scale=extractor["finest_scale"],
    )
    roi_head.load_state_dict(convert_roi_head(state_dict("roi")))
    return roi_head.eval()


def roi_test_config() -> RoITestConfig:
    """The fixture's RoI head test configuration."""
    cfg = config("roi")["test_cfg"]
    return RoITestConfig(
        score_thr=cfg["score_thr"],
        iou_threshold=cfg["nms"]["iou_thr"],
        max_per_img=cfg["max_per_img"],
    )
