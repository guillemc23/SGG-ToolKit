"""Tests for the cv2-compatible polygon rasteriser.

The fixture holds ``cv2.fillPoly`` masks from OpenCV 4.11, written by
``scripts/legacy/dump_relation_fixtures.py raster`` in the legacy environment.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from eosgg.ops.raster import fill_poly

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "raster_parity_v1.pt"


@pytest.mark.skipif(not FIXTURE.exists(), reason="raster fixture not present")
def test_matches_cv2_fill_poly() -> None:
    data = torch.load(FIXTURE, weights_only=False)
    polys, size = data["polys"], data["meta/size"]
    bits = np.unpackbits(data["masks_packed"].numpy())[: len(polys) * size * size]
    expected = torch.from_numpy(bits.reshape(len(polys), size, size).astype(bool))
    ours = fill_poly(polys, size)
    mismatched = (ours != expected).flatten(1).any(dim=1)
    assert not mismatched.any(), (
        f"{int(mismatched.sum())} masks differ, first {polys[mismatched][:3]}"
    )


def test_axis_aligned_rectangle_is_inclusive() -> None:
    square = torch.tensor([[[2, 3], [6, 3], [6, 5], [2, 5]]])
    mask = fill_poly(square, 10)[0]
    expected = torch.zeros(10, 10, dtype=torch.bool)
    expected[3:6, 2:7] = True
    assert torch.equal(mask, expected)


def test_outside_and_empty() -> None:
    far = torch.tensor([[[30, 30], [40, 30], [40, 40], [30, 40]]])
    assert not fill_poly(far, 10).any()
    assert fill_poly(torch.zeros(0, 4, 2, dtype=torch.long), 10).shape == (0, 10, 10)


def test_bad_shape_raises() -> None:
    with pytest.raises(ValueError, match="must have shape"):
        fill_poly(torch.zeros(3, 4), 10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_matches_cpu() -> None:
    gen = torch.Generator().manual_seed(0)
    polys = torch.randint(-20, 50, (500, 4, 2), generator=gen)
    torch.testing.assert_close(fill_poly(polys.cuda(), 27).cpu(), fill_poly(polys, 27))
