import math

import pytest
import torch

from eosgg.data.star import boxes_sample
from eosgg.data.transforms import (
    Compose,
    Normalize,
    RandomFlip,
    RandomRotate90,
    flip,
    rotate90,
)
from eosgg.ops.obb import obb2hbb, obb2poly, poly2obb_min_area
from eosgg.ops.rotated import box_iou_rotated

H, W = 30, 50


def _sample() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    n = 20
    centre = torch.rand(n, 2, generator=gen) * torch.tensor([W, H])
    sides = torch.sort(torch.rand(n, 2, generator=gen) * 8 + 1, dim=1, descending=True).values
    angle = (torch.rand(n, 1, generator=gen) - 0.5) * math.pi
    boxes = torch.cat((centre, sides, angle), dim=1)
    sample = boxes_sample(boxes, torch.arange(n), torch.tensor([[0, 1, 2]]))
    sample["image"] = torch.rand(3, H, W, generator=gen)
    return sample


def _map_points(points: torch.Tensor, fn: str, k: int = 0) -> torch.Tensor:
    """Apply the image-space point map of a transform to (N, 4, 2) corners."""
    x, y = points[..., 0].clone(), points[..., 1].clone()
    if fn == "horizontal":
        x = W - x
    elif fn == "vertical":
        y = H - y
    elif fn == "diagonal":
        x, y = W - x, H - y
    elif fn == "rot90":
        width, height = W, H
        for _ in range(k):
            x, y = y, width - x
            width, height = height, width
    return torch.stack((x, y), dim=-1)


def _assert_boxes_follow(
    before: dict[str, torch.Tensor], after: dict[str, torch.Tensor], fn: str, k: int = 0
) -> None:
    """The transformed boxes equal the boxes through the transformed corners."""
    mapped = _map_points(obb2poly(before["bbox_xywha"]).unflatten(-1, (4, 2)), fn, k)
    hbb = torch.cat((mapped.amin(dim=1), mapped.amax(dim=1)), dim=1)
    torch.testing.assert_close(after["bbox_xyxy"], hbb, atol=1e-4, rtol=0)
    expected = poly2obb_min_area(mapped.flatten(-2).double())
    iou = box_iou_rotated(after["bbox_xywha"].double(), expected, aligned=True)
    assert iou.min() > 1 - 1e-4
    # Derived keys are consistent with the canonical boxes, and le90 holds.
    torch.testing.assert_close(after["bbox"], obb2poly(after["bbox_xywha"]))
    torch.testing.assert_close(after["bbox_xyxy"], obb2hbb(after["bbox_xywha"]))
    angles = after["bbox_xywha"][:, 4]
    assert ((angles >= -math.pi / 2) & (angles < math.pi / 2)).all()
    assert (after["bbox_xywha"][:, 2] >= after["bbox_xywha"][:, 3]).all()
    assert torch.equal(after["label"], before["label"])
    assert torch.equal(after["relation"], before["relation"])


@pytest.mark.parametrize("direction", ["horizontal", "vertical", "diagonal"])
def test_flip(direction: str) -> None:
    sample = _sample()
    out = flip(sample, direction)  # type: ignore[arg-type]
    dims = {"horizontal": [-1], "vertical": [-2], "diagonal": [-2, -1]}[direction]
    assert torch.equal(out["image"], sample["image"].flip(dims))
    _assert_boxes_follow(sample, out, direction)
    if direction == "diagonal":
        torch.testing.assert_close(out["bbox_xywha"][:, 4], sample["bbox_xywha"][:, 4])


def test_flip_twice_is_identity() -> None:
    sample = _sample()
    back = flip(flip(sample, "horizontal"), "horizontal")
    torch.testing.assert_close(back["bbox_xyxy"], sample["bbox_xyxy"], atol=1e-5, rtol=0)
    torch.testing.assert_close(back["bbox_xywha"][:, :4], sample["bbox_xywha"][:, :4])


@pytest.mark.parametrize("k", [1, 2, 3, -1, 4])
def test_rotate90(k: int) -> None:
    sample = _sample()
    out = rotate90(sample, k)
    assert torch.equal(out["image"], torch.rot90(sample["image"], k, dims=(-2, -1)))
    _assert_boxes_follow(sample, out, "rot90", k % 4)


def test_rotate90_matches_pixels() -> None:
    sample = _sample()
    sample["image"] = torch.zeros(1, H, W)
    sample["image"][0, 3, 40] = 1.0  # pixel centre (40.5, 3.5)
    out = rotate90(sample, 1)
    y, x = (out["image"][0] == 1).nonzero()[0].tolist()
    assert (x + 0.5, y + 0.5) == (3.5, W - 40.5)


def test_random_transforms_respect_probability() -> None:
    sample = _sample()
    assert RandomFlip(p=0.0)(sample) is sample
    assert RandomRotate90(p=0.0)(sample) is sample
    torch.manual_seed(0)
    flipped = RandomFlip(p=1.0, directions=("vertical",))(sample)
    assert torch.equal(flipped["image"], sample["image"].flip(-2))
    rotated = RandomRotate90(p=1.0)(sample)
    assert not torch.equal(rotated["bbox_xywha"], sample["bbox_xywha"])


def test_random_transforms_validate() -> None:
    with pytest.raises(ValueError, match="p must be"):
        RandomFlip(p=1.5)
    with pytest.raises(ValueError, match="direction"):
        RandomFlip(directions=())
    with pytest.raises(ValueError, match="p must be"):
        RandomRotate90(p=-0.1)


def test_normalize() -> None:
    sample = {"image": torch.full((3, 2, 2), 10.0)}
    out = Normalize(mean=[10.0, 0.0, 5.0], std=[1.0, 2.0, 5.0])(sample)
    assert out["image"][:, 0, 0].tolist() == [0.0, 5.0, 1.0]
    with pytest.raises(ValueError, match="same length"):
        Normalize([0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        Normalize([0.0], [0.0])


def test_compose_applies_in_order() -> None:
    sample = _sample()
    out = Compose([lambda s: flip(s, "horizontal"), lambda s: rotate90(s, 1)])(sample)
    expected = rotate90(flip(sample, "horizontal"), 1)
    torch.testing.assert_close(out["bbox_xywha"], expected["bbox_xywha"])
