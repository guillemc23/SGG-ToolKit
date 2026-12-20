"""Parity tests against MMCV 1.6.0 / mmrotate outputs.

The fixture is produced by ``scripts/legacy/dump_mmcv_fixtures.py`` in the legacy environment
(``scripts/legacy/setup_env.sh``). Tests skip when the fixture file is missing.
"""

from pathlib import Path

import pytest
import torch

from eosgg.ops import obb as obb_ops
from eosgg.ops.roi_align_rotated import roi_align_rotated
from eosgg.ops.rotated import batched_nms_rotated, box_iou_rotated, nms_rotated
from eosgg.structures import BoxList

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "mmcv_parity_v1.pt"

pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="MMCV parity fixture not present")

THRESHOLDS = (0.1, 0.3, 0.5, 0.7)


@pytest.fixture(scope="module")
def fx() -> dict[str, torch.Tensor]:
    """Load the MMCV parity fixture once per module."""
    data: dict[str, torch.Tensor] = torch.load(FIXTURE, weights_only=True)
    return data


def _angle_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Absolute angle difference modulo pi (le90 boxes are pi-periodic)."""
    d = torch.remainder(a - b + torch.pi / 2, torch.pi) - torch.pi / 2
    return d.abs()


def test_metadata(fx: dict[str, torch.Tensor]) -> None:
    assert fx["meta/mmcv"] == "1.6.0"
    assert fx["meta/fixture_version"] == 1


@pytest.mark.parametrize("mode", ["iou", "iof"])
def test_box_iou_rotated_pairwise(fx: dict[str, torch.Tensor], mode: str) -> None:
    key = "iou/pairwise" if mode == "iou" else "iou/pairwise_iof"
    ours = box_iou_rotated(fx["iou/boxes1"], fx["iou/boxes2"], mode=mode)  # type: ignore[arg-type]
    torch.testing.assert_close(ours, fx[key], atol=1e-6, rtol=0)


def test_box_iou_rotated_aligned(fx: dict[str, torch.Tensor]) -> None:
    n = len(fx["iou/aligned"])
    ours = box_iou_rotated(fx["iou/boxes1"][:n], fx["iou/boxes2"][:n], aligned=True)
    torch.testing.assert_close(ours, fx["iou/aligned"], atol=1e-6, rtol=0)


@pytest.mark.parametrize("thr", THRESHOLDS)
def test_nms_rotated(fx: dict[str, torch.Tensor], thr: float) -> None:
    keep = nms_rotated(fx["nms/boxes"], fx["nms/scores"], thr)
    assert keep.tolist() == fx[f"nms/keep_{thr}"].tolist()


@pytest.mark.parametrize("thr", THRESHOLDS)
def test_batched_nms_rotated(fx: dict[str, torch.Tensor], thr: float) -> None:
    keep = batched_nms_rotated(fx["nms/boxes"], fx["nms/scores"], fx["nms/labels"], thr)
    assert keep.tolist() == fx[f"nms/keep_labels_{thr}"].tolist()


@pytest.mark.parametrize("index", range(5))
def test_roi_align_rotated(fx: dict[str, torch.Tensor], index: int) -> None:
    prefix = f"roi/{index}"
    out_h, out_w, scale, sampling, aligned, clockwise = fx[f"{prefix}/config"].tolist()
    features = fx["roi/features"].clone().requires_grad_(True)
    out = roi_align_rotated(
        features,
        fx[f"{prefix}/rois"],
        (int(out_h), int(out_w)),
        scale,
        int(sampling),
        bool(aligned),
        bool(clockwise),
    )
    (out * fx[f"{prefix}/grad_weights"]).sum().backward()
    torch.testing.assert_close(out, fx[f"{prefix}/output"], atol=1e-5, rtol=0)
    assert features.grad is not None
    torch.testing.assert_close(features.grad, fx[f"{prefix}/features_grad"], atol=1e-5, rtol=0)


def test_obb2poly_and_poly2obb(fx: dict[str, torch.Tensor]) -> None:
    torch.testing.assert_close(obb_ops.obb2poly(fx["tf/obbs"]), fx["tf/obb2poly"])
    torch.testing.assert_close(obb_ops.poly2obb(fx["tf/obb2poly"]), fx["tf/poly2obb"])
    torch.testing.assert_close(obb_ops.poly2obb(fx["tf/quads"]), fx["tf/poly2obb_quads"])


def test_poly2obb_min_area_matches_cv2_area(fx: dict[str, torch.Tensor]) -> None:
    # mmrotate ``poly2obb_np`` (cv2.minAreaRect, float32). Orientation may differ on area ties.
    ours = obb_ops.poly2obb_min_area(fx["tf/quads"])
    ref = fx["tf/poly2obb_np"]
    torch.testing.assert_close(ours[:, 2] * ours[:, 3], ref[:, 2] * ref[:, 3], rtol=1e-4, atol=0)


def test_obb2hbb(fx: dict[str, torch.Tensor]) -> None:
    # mmrotate returns the enclosing HBB as an le90 OBB; ours returns xyxy.
    ours = obb_ops.obb2hbb(fx["tf/obbs"])
    torch.testing.assert_close(obb_ops.hbb2obb(ours), fx["tf/obb2hbb"])


def test_hbb2obb(fx: dict[str, torch.Tensor]) -> None:
    torch.testing.assert_close(obb_ops.hbb2obb(fx["tf/hbbs"]), fx["tf/hbb2obb"])


@pytest.mark.parametrize("direction", ["horizontal", "vertical", "diagonal"])
def test_flip_matches_rrandomflip(fx: dict[str, torch.Tensor], direction: str) -> None:
    height, width = fx["tf/flip_img_hw"].tolist()
    boxes = BoxList(fx["tf/obbs"], (width, height), mode="xywha")
    if direction == "diagonal":
        flipped = boxes.flip("horizontal").flip("vertical").boxes
    else:
        flipped = boxes.flip(direction).boxes  # type: ignore[arg-type]
    ref = fx[f"tf/flip_{direction}"].clone()
    # mmrotate mirrors with the discrete ``size - x - 1``; eosgg uses continuous ``size - x``
    # (ADR-0006).
    if direction in ("horizontal", "diagonal"):
        ref[:, 0] += 1
    if direction in ("vertical", "diagonal"):
        ref[:, 1] += 1
    torch.testing.assert_close(flipped[:, :4], ref[:, :4])
    assert _angle_diff(flipped[:, 4], ref[:, 4]).max() < 1e-9
