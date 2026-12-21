"""Parity of the converted HBB HOD-Net checkpoint with the STAR toolkit (local data only).

Needs ``EOSGG_HBB_WEIGHTS`` (``HBB_swin_L_OBD.pth``) and the fixtures written by
``scripts/legacy/dump_hbb_fixtures.py checkpoint`` and ``hodnet`` under ``data/processed``;
the whole-image test also needs ``EOSGG_STAR_ROOT`` (the folder holding ``STAR-object``).
"""

import io
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eosgg.models.convert import load_hodnet, load_hodnet_branch
from eosgg.models.detectors.hodnet import HBB_HODNET
from eosgg.models.detectors.roi_head import Detections
from eosgg.ops.hbb import box_iou

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
BRANCH_FIXTURE = DATA / "hbb_branch_parity_v1.pt"
HODNET_FIXTURE = DATA / "hbb_hodnet_parity_v1.pt"
WEIGHTS = os.environ.get("EOSGG_HBB_WEIGHTS")
STAR_ROOT = os.environ.get("EOSGG_STAR_ROOT")

pytestmark = pytest.mark.skipif(
    WEIGHTS is None or not Path(WEIGHTS).is_file(),
    reason="needs EOSGG_HBB_WEIGHTS (HBB_swin_L_OBD.pth)",
)


def _class_major(det: Detections) -> Detections:
    """Detections grouped by class like the legacy per-class lists, score order inside."""
    return det.index(det.labels.argsort(stable=True))


@pytest.mark.skipif(not BRANCH_FIXTURE.is_file(), reason="local HBB branch fixture missing")
def test_branch_matches_lib_mmdet() -> None:
    assert WEIGHTS is not None
    data = torch.load(BRANCH_FIXTURE, weights_only=True)
    model = load_hodnet_branch(Path(WEIGHTS))
    assert model.box_type == "hbb"
    png = bytes(data["image_png"].numpy().tobytes())
    with Image.open(io.BytesIO(png)) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
    det = _class_major(model.detect([pixels])[0])
    with torch.no_grad():
        batch, sizes = model.preprocess([pixels])
        proposals = model.rpn_head.predict(model.features(batch), model.config.rpn_test, sizes[0])

    # Measured on CPU: proposals within 2e-4 px, apart from one exact score tie whose two
    # proposals the legacy (unstable) sort orders the other way.
    expected = data["proposals"]
    assert proposals[0].shape == expected.shape
    distance = (proposals[0][:, None] - expected[None]).abs().amax(dim=-1)
    nearest, match = distance.min(dim=1)
    assert nearest.max().item() < 2e-3
    assert match.unique().numel() == len(expected)
    assert (match != torch.arange(len(expected))).sum().item() <= 2

    assert len(det) == len(data["dets"])
    torch.testing.assert_close(det.labels, data["labels"] + 1)
    torch.testing.assert_close(det.scores, data["dets"][:, 4], atol=1e-4, rtol=0)
    torch.testing.assert_close(det.boxes, data["dets"][:, :4], atol=2e-3, rtol=0)
    torch.testing.assert_close(det.class_logits.roll(-1, dims=1), data["logits"], atol=2e-3, rtol=0)
    assert det.boxes_per_class is not None
    torch.testing.assert_close(det.boxes_per_class, data["boxes_per_class"], atol=2e-3, rtol=0)


@pytest.mark.skipif(
    STAR_ROOT is None or not HODNET_FIXTURE.is_file(),
    reason="needs EOSGG_STAR_ROOT and the local HBB HOD-Net fixture",
)
def test_hodnet_matches_legacy() -> None:
    assert WEIGHTS is not None and STAR_ROOT is not None
    data = torch.load(HODNET_FIXTURE, weights_only=True)
    matches = sorted(Path(STAR_ROOT).glob(f"STAR-object/*/*/{data['meta/image']}"))
    assert matches, f"{data['meta/image']} not found under {STAR_ROOT}"
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(matches[0]) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
    assert tuple(pixels.shape[1:]) == tuple(data["meta/size"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_hodnet(Path(WEIGHTS)).to(device)
    assert model.config == HBB_HODNET
    det = model.detect(pixels, size_divisor=int(data["meta/pad"]))
    boxes, scores, labels = det.boxes.cpu(), det.scores.cpu(), det.labels.cpu()

    # Measured on GPU: the same 169 detections as the legacy CPU run, IoU above 0.99998,
    # scores within 6e-6, boxes within 1e-3 px and logits within 3e-4.
    expected, expected_labels = data["dets"], data["labels"] + 1
    # Match every detection to a legacy one of the same class and (nearly) the same score and
    # box; near-ties of the RPN may swap one detection on other hardware.
    same = (labels[:, None] == expected_labels[None]) & (
        (scores[:, None] - expected[None, :, 4]).abs() < 1e-3
    )
    score = torch.where(same, box_iou(boxes, expected[:, :4]), 0.0)
    best, match = score.max(dim=1)
    unmatched = int((best < 0.9999).sum())
    assert abs(len(det) - len(expected)) <= 1
    assert unmatched <= 1
    good = best >= 0.9999
    assert match[good].unique().numel() == int(good.sum())
    torch.testing.assert_close(scores[good], expected[match[good], 4], atol=1e-4, rtol=0)
    assert det.boxes_per_class is not None
    torch.testing.assert_close(
        det.boxes_per_class.cpu()[good], data["boxes_per_class"][match[good]], atol=0.05, rtol=0
    )
    torch.testing.assert_close(
        det.class_logits.cpu()[good].roll(-1, dims=1),
        data["logits"][match[good]],
        atol=5e-3,
        rtol=0,
    )
