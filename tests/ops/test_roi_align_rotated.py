import math

import pytest
import torch
from torchvision.ops import roi_align

from eosgg.ops.obb import obb2corners
from eosgg.ops.roi_align_rotated import RoIAlignRotated, roi_align_rotated


def _random_hbb_rois(
    k: int, n_images: int, size: float, seed: int, min_side: float = 0.5
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    xy = torch.rand(k, 2, generator=gen, dtype=torch.float64) * size * 0.8 - size * 0.05
    wh = torch.rand(k, 2, generator=gen, dtype=torch.float64) * size * 0.4 + min_side
    batch = torch.randint(0, n_images, (k, 1), generator=gen).to(torch.float64)
    return torch.cat((batch, xy, xy + wh), dim=1)


def _hbb_to_rotated_rois(rois: torch.Tensor) -> torch.Tensor:
    b, x1, y1, x2, y2 = rois.unbind(1)
    zeros = torch.zeros_like(b)
    return torch.stack((b, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, zeros), dim=1)


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("sampling_ratio", [1, 2, 3])
@pytest.mark.parametrize("spatial_scale", [1.0, 0.25])
def test_zero_angle_matches_torchvision(
    aligned: bool, sampling_ratio: int, spatial_scale: float
) -> None:
    gen = torch.Generator().manual_seed(0)
    features = torch.randn(2, 3, 20, 24, generator=gen, dtype=torch.float64)
    size = 24 / spatial_scale
    # Without alignment, RoIs smaller than one feature pixel are clamped differently: torchvision
    # grows them from the top-left corner, mmcv's rotated kernel (and ours) around the centre.
    # Compare only where both definitions agree; the clamp is covered separately below.
    min_side = 0.5 if aligned else 1.0 / spatial_scale
    rois = _random_hbb_rois(40, 2, size, seed=1, min_side=min_side)
    expected = roi_align(features, rois, (5, 7), spatial_scale, sampling_ratio, aligned)
    ours = roi_align_rotated(
        features, _hbb_to_rotated_rois(rois), (5, 7), spatial_scale, sampling_ratio, aligned
    )
    torch.testing.assert_close(ours, expected)


def test_unaligned_small_rois_are_clamped_around_the_centre() -> None:
    features = torch.arange(100, dtype=torch.float64).view(1, 1, 10, 10)
    tiny = torch.tensor([[0, 5.0, 5.0, 0.2, 0.2, 0.0]], dtype=torch.float64)
    unit = torch.tensor([[0, 5.0, 5.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
    torch.testing.assert_close(
        roi_align_rotated(features, tiny, 2, 1.0, aligned=False),
        roi_align_rotated(features, unit, 2, 1.0, aligned=False),
    )


def test_samples_inside_the_rotated_box() -> None:
    # Feature map that is 1 inside a rotated rectangle and 0 elsewhere.
    obb = torch.tensor([[32.0, 32.0, 44.0, 16.0, 0.6]], dtype=torch.float64)
    corners = obb2corners(obb)[0]
    ys, xs = torch.meshgrid(
        torch.arange(64, dtype=torch.float64) + 0.5,
        torch.arange(64, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    origin, ab, ad = corners[0], corners[1] - corners[0], corners[3] - corners[0]
    rel = torch.stack((xs, ys), dim=-1) - origin
    pa, pd = (rel * ab).sum(-1) / ab.dot(ab), (rel * ad).sum(-1) / ad.dot(ad)
    mask = ((pa >= 0) & (pa <= 1) & (pd >= 0) & (pd <= 1)).to(torch.float64)
    features = mask[None, None]

    shrunk = obb.clone()
    shrunk[:, 2:4] *= 0.6
    rois = torch.cat((torch.zeros(1, 1, dtype=torch.float64), shrunk), dim=1)
    inside = roi_align_rotated(features, rois, 7, 1.0, clockwise=True)
    torch.testing.assert_close(inside, torch.ones_like(inside))
    # The opposite angle sense samples a mirrored region and leaves the rectangle.
    mirrored = roi_align_rotated(features, rois, 7, 1.0, clockwise=False)
    assert mirrored.min() < 0.5


def test_half_turn_flips_output() -> None:
    gen = torch.Generator().manual_seed(2)
    features = torch.randn(1, 4, 32, 32, generator=gen, dtype=torch.float64)
    rois = torch.tensor([[0, 16.0, 15.0, 14.0, 8.0, 0.4]], dtype=torch.float64)
    turned = rois.clone()
    turned[:, 5] += math.pi
    a = roi_align_rotated(features, rois, (4, 6), 1.0)
    b = roi_align_rotated(features, turned, (4, 6), 1.0)
    torch.testing.assert_close(b, a.flip(dims=(2, 3)))


def test_gradients_flow_to_features() -> None:
    gen = torch.Generator().manual_seed(3)
    features = torch.randn(1, 2, 9, 9, generator=gen, dtype=torch.float64, requires_grad=True)
    rois = torch.tensor(
        [[0, 4.3, 4.1, 5.2, 3.7, 0.3], [0, 3.0, 5.5, 4.0, 2.0, -1.1]], dtype=torch.float64
    )
    assert torch.autograd.gradcheck(lambda f: roi_align_rotated(f, rois, 3, 1.0), (features,))


def test_module_and_empty_rois() -> None:
    module = RoIAlignRotated(7, 0.25, sampling_ratio=2)
    features = torch.randn(1, 8, 16, 16)
    assert module(features, torch.zeros(0, 6)).shape == (0, 8, 7, 7)
    rois = torch.tensor([[0, 30.0, 30.0, 20.0, 10.0, 0.2]])
    assert module(features, rois).shape == (1, 8, 7, 7)
    assert "sampling_ratio=2" in repr(module)


def test_invalid_arguments() -> None:
    features = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="sampling_ratio"):
        roi_align_rotated(features, torch.zeros(1, 6), 2, 1.0, sampling_ratio=0)
    with pytest.raises(ValueError, match="rois"):
        roi_align_rotated(features, torch.zeros(1, 5), 2, 1.0)
    with pytest.raises(ValueError, match="features"):
        roi_align_rotated(torch.zeros(4, 4), torch.zeros(1, 6), 2, 1.0)
    with pytest.raises(ValueError, match="sampling_ratio"):
        RoIAlignRotated(7, 1.0, sampling_ratio=0)
