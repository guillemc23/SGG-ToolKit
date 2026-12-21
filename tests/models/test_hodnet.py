"""Tests for HOD-Net large-image inference (tiling, pyramid, refinement, merging)."""

from collections.abc import Sequence
from typing import cast

import pytest
import torch
from torch import nn

from eosgg.models.detectors.hodnet import HODNet, HODNetConfig, merge_detections
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN
from eosgg.models.detectors.roi_head import Detections


class FakeBranch(nn.Module):
    """Stands in for an OrientedRCNN: one fixed detection at the centre of every tile."""

    def __init__(self, label: int, score: float = 0.9) -> None:
        super().__init__()
        self.register_buffer("pixel_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.ones(1, 3, 1, 1))
        self.label = label
        self.score = score
        self.tiles: list[torch.Tensor] = []

    def predict(self, batch: torch.Tensor, sizes: Sequence[tuple[int, int]]) -> list[Detections]:
        size = sizes[0][0]
        out = []
        for tile in batch:
            self.tiles.append(tile)
            box = torch.tensor([[size / 2, size / 2, 10.0, 4.0, 0.0]])
            out.append(
                Detections(
                    box,
                    torch.tensor([self.score]),
                    torch.tensor([self.label]),
                    torch.zeros(1, 3),
                    torch.tensor([0]),
                )
            )
        return out


def _hodnet(full: FakeBranch, coarse: FakeBranch, **kwargs: object) -> HODNet:
    config = HODNetConfig(tile_size=64, tile_gap=16, **kwargs)  # type: ignore[arg-type]
    return HODNet(cast(OrientedRCNN, full), cast(OrientedRCNN, coarse), config)


def test_small_image_uses_one_padded_full_resolution_tile() -> None:
    full, coarse = FakeBranch(label=2), FakeBranch(label=3)
    image = torch.full((3, 40, 50), 7.0)
    det = _hodnet(full, coarse).detect(image)
    assert len(full.tiles) == 1 and not coarse.tiles
    tile = full.tiles[0]
    assert tile.shape == (3, 64, 64)
    assert torch.equal(tile[:, :40, :50], image)
    torch.testing.assert_close(tile[:, 50, 60], torch.tensor(HODNetConfig().padding_value))
    assert det.labels.tolist() == [2]


def test_large_image_pyramid_branches_and_scaling() -> None:
    full, coarse = FakeBranch(label=2), FakeBranch(label=3)
    # 200 x 150 -> levels 100 x 75 (scale 2, full branch) and 50 x 37 (scale 4, coarse).
    det = _hodnet(full, coarse, refine_classes=None, merge_iou=0.99).detect(
        torch.zeros(3, 150, 200)
    )
    # Level 1: windows (0,0),(36,0),(0,11),(36,11) on 100 x 75, each refined by 4 full tiles.
    assert len(full.tiles) == 4 + 4 * 4
    assert len(coarse.tiles) == 1
    centres = {tuple(round(v) for v in b[:2].tolist()) for b in det.boxes}
    assert (64, 64) in centres  # level-1 tile (0, 0): (0 + 32) * 2
    assert (136, 86) in centres  # level-1 tile (36, 11): (36 + 32) * 2, (11 + 32) * 2
    assert (128, 128) in centres  # level-2 tile: 32 * 4
    assert (32 + 64, 32 + 64) in centres  # refinement tile at (64, 64) of tile (0, 0)
    sides = {round(b[2].item()) for b in det.boxes}
    assert sides == {10, 20, 40}


def test_refinement_only_for_trigger_classes() -> None:
    full, coarse = FakeBranch(label=2), FakeBranch(label=3)
    _hodnet(full, coarse, refine_classes=(1,)).detect(torch.zeros(3, 150, 200))
    assert len(full.tiles) == 4  # label 2 never triggers refinement
    ship = FakeBranch(label=1)
    _hodnet(ship, FakeBranch(label=3), refine_classes=(1,)).detect(torch.zeros(3, 150, 200))
    assert len(ship.tiles) == 4 + 16


def test_refinement_needs_an_exact_half_scale() -> None:
    full = FakeBranch(label=1)
    # Width 201: the first level is 100 wide, a scale of 2.01, so no refinement (as legacy).
    _hodnet(full, FakeBranch(label=3)).detect(torch.zeros(3, 150, 201))
    assert len(full.tiles) == 4


def test_size_divisor_pads_with_zeros_and_enables_refinement() -> None:
    full = FakeBranch(label=1)
    # Width 201 padded to 208: the first level is 104 wide, an exact half, so it refines.
    _hodnet(full, FakeBranch(label=3)).detect(torch.zeros(3, 150, 201), size_divisor=16)
    assert len(full.tiles) == 4 + 4 * 4
    small = FakeBranch(label=2)
    _hodnet(small, FakeBranch(label=3)).detect(torch.full((3, 40, 50), 7.0), size_divisor=16)
    tile = small.tiles[0]
    assert torch.equal(tile[:, 40:48, :64], torch.zeros(3, 8, 64))  # zero pad up to 48 x 64
    assert torch.equal(tile[:, :48, 50:64], torch.zeros(3, 48, 14))


def test_merge_detections_is_per_class() -> None:
    box = torch.tensor([[10.0, 10.0, 8.0, 4.0, 0.0]])
    parts = [
        Detections(
            box, torch.tensor([0.9]), torch.tensor([1]), torch.zeros(1, 3), torch.tensor([0])
        ),
        Detections(
            box, torch.tensor([0.8]), torch.tensor([1]), torch.zeros(1, 3), torch.tensor([5])
        ),
        Detections(
            box, torch.tensor([0.7]), torch.tensor([2]), torch.zeros(1, 3), torch.tensor([6])
        ),
    ]
    merged = merge_detections(parts, 0.4)
    assert merged.scores.tolist() == pytest.approx([0.9, 0.7])
    assert merged.labels.tolist() == [1, 2]
    empty = Detections(torch.zeros(0, 5), torch.zeros(0), torch.zeros(0, dtype=torch.long),
                       torch.zeros(0, 3), torch.zeros(0, dtype=torch.long))  # fmt: skip
    assert len(merge_detections([empty], 0.4)) == 0
