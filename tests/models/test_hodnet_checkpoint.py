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
