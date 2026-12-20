"""Parity of one HOD-Net branch with the real checkpoint (local only).

Needs the published weights (``EOSGG_HODNET_WEIGHTS=/path/to/OBB_swin_L_OBD.pth``) and the
fixture written by ``scripts/legacy/dump_detector_fixtures.py checkpoint`` at
``data/processed/hodnet_branch_parity_v1.pt``; skipped otherwise.
"""

import io
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from tests.models import detector_fixture as fx

from eosgg.models.convert import load_hodnet_branch
from eosgg.ops.rotated import box_iou_rotated

FIXTURE = Path(__file__).resolve().parents[2] / "data" / "processed" / "hodnet_branch_parity_v1.pt"
WEIGHTS = os.environ.get("EOSGG_HODNET_WEIGHTS")

pytestmark = pytest.mark.skipif(
    WEIGHTS is None or not Path(WEIGHTS).is_file() or not FIXTURE.is_file(),
    reason="needs EOSGG_HODNET_WEIGHTS and the local HOD-Net fixture",
)


def test_branch_matches_mmrotate() -> None:
    assert WEIGHTS is not None
    data = torch.load(FIXTURE, weights_only=True)
    model = load_hodnet_branch(Path(WEIGHTS), data["meta/branch"])
    png = bytes(data["image_png"].numpy().tobytes())
    with Image.open(io.BytesIO(png)) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)

    batch, sizes = model.preprocess([pixels])
    with torch.no_grad():
        pyramid = model.features(batch)
        for i, level in enumerate(pyramid):
            key = f"fpn{i}"
            shape = tuple(data[f"{key}/shape"].tolist())
            assert tuple(level.shape) == shape
            index = (torch.arange(len(data[f"{key}/values"])) * fx.SAMPLE_STRIDE) % level.numel()
            torch.testing.assert_close(
                level.flatten()[index], data[f"{key}/values"], atol=1e-4, rtol=1e-4
            )
        proposals = model.rpn_head.predict(pyramid, model.config.rpn_test)[0]
        det = model.roi_head.predict(pyramid, [proposals], sizes, model.config.roi_test)[0]

    # Measured on CPU: features within 8e-6, all proposals in the same order, detections
    # within 4e-5 px. The margins allow for other hardware.
    expected = data["proposals"]
    assert proposals.shape == expected.shape
    torch.testing.assert_close(proposals[:, 5], expected[:, 5], atol=1e-4, rtol=0)
    assert box_iou_rotated(proposals[:, :5], expected[:, :5], aligned=True).min().item() > 0.999

    assert len(det) == len(data["dets"])
    torch.testing.assert_close(det.labels, data["labels"] + 1)
    torch.testing.assert_close(det.scores, data["dets"][:, 5], atol=1e-4, rtol=0)
    assert box_iou_rotated(det.boxes, data["dets"][:, :5], aligned=True).min().item() > 0.9999
    torch.testing.assert_close(det.boxes[:, :4], data["dets"][:, :4], atol=1e-3, rtol=0)


HODNET_FIXTURE = FIXTURE.with_name("hodnet_parity_v1.pt")
STAR_ROOT = os.environ.get("EOSGG_STAR_ROOT")


@pytest.mark.skipif(
    STAR_ROOT is None or not HODNET_FIXTURE.is_file(),
    reason="needs EOSGG_STAR_ROOT and the local HOD-Net pyramid fixture",
)
def test_hodnet_pyramid_matches_legacy() -> None:
    assert WEIGHTS is not None and STAR_ROOT is not None
    from eosgg.models.convert import load_hodnet

    data = torch.load(HODNET_FIXTURE, weights_only=True)
    # Images live at STAR-object/<split>/<folder>/<name>; avoid a slow recursive search.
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
    det = model.detect(pixels)

    # Measured on GPU: the same 856 detections as the legacy run on CPU, scores within
    # 1.5e-5, boxes with IoU above 0.99998 and class logits within 6e-4.
    expected, labels = data["dets"], data["labels"] + 1
    assert len(det) == len(expected)
    boxes, scores, ours_labels = det.boxes.cpu(), det.scores.cpu(), det.labels.cpu()
    same = (ours_labels[:, None] == labels[None]) & (
        (scores[:, None] - expected[None, :, 5]).abs() < 1e-3
    )
    # Zero-area boxes (the coder can output them) have IoU 0 with everything: match by values.
    close = (boxes[:, None, :4] - expected[None, :, :4]).abs().amax(-1) < 0.05
    score = torch.where(same, box_iou_rotated(boxes, expected[:, :5]), 0.0)
    score = torch.where(same & close, score.clamp(min=1.0), score)
    best, match = score.max(dim=1)
    assert best.min().item() > 0.9999
    assert match.unique().numel() == len(expected)
    torch.testing.assert_close(scores, expected[match, 5], atol=1e-4, rtol=0)
    legacy_logits = data["class_logits"][match].roll(1, dims=1)  # background last -> first
    torch.testing.assert_close(det.class_logits.cpu(), legacy_logits, atol=5e-3, rtol=0)
