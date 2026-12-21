"""Tests for the cv2-compatible bilinear resize.

The fixture holds ``cv2.resize(..., INTER_LINEAR)`` outputs of OpenCV 4.11, written by
``scripts/legacy/dump_relation_fixtures.py resize`` in the legacy environment.
"""

from pathlib import Path

import pytest
import torch

from eosgg.ops.resize import resize_bilinear_u8

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "resize_parity_v1.pt"


@pytest.mark.skipif(not FIXTURE.exists(), reason="resize fixture not present")
def test_matches_cv2_resize() -> None:
    data = torch.load(FIXTURE, weights_only=True)
    for i in range(int(data["meta/cases"])):
        image, expected = data[f"{i}/image"], data[f"{i}/resized"]
        out = resize_bilinear_u8(image, (expected.shape[-2], expected.shape[-1]))
        diff = (out.int() - expected.int()).abs()
        if expected.shape[-1] < image.shape[-1]:
            assert torch.equal(out, expected), f"case {i}: shrinking must be exact"
        else:
            # Enlarging: OpenCV's SIMD path rounds a few pixels differently.
            assert diff.max() <= 1
            assert (diff > 0).float().mean() < 0.01


def test_constant_image_and_identity() -> None:
    flat = torch.full((3, 40, 50), 77, dtype=torch.uint8)
    assert (resize_bilinear_u8(flat, (13, 17)) == 77).all()
    image = torch.randint(0, 256, (3, 20, 30), dtype=torch.uint8)
    assert torch.equal(resize_bilinear_u8(image, (20, 30)), image)


def test_float_input_is_rounded() -> None:
    image = torch.randint(0, 256, (1, 21, 33), dtype=torch.uint8)
    noisy = image.float() + 0.3
    assert torch.equal(resize_bilinear_u8(noisy, (7, 11)), resize_bilinear_u8(image, (7, 11)))


@pytest.mark.parametrize(("shape", "size"), [((20, 30), (5, 5)), ((3, 20, 30), (0, 5))])
def test_bad_arguments_raise(shape: tuple[int, ...], size: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="must"):
        resize_bilinear_u8(torch.zeros(shape), size)
