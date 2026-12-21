"""Tests for HOD-Net large-image inference (tiling, pyramid, refinement, merging)."""

from collections.abc import Sequence
from typing import cast

import pytest
import torch
from torch import nn

from eosgg.models.detectors.hodnet import (
    HBB_HODNET,
    SPLIT_PADDING,
    HODNet,
    HODNetConfig,
    merge_detections,
)
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN
from eosgg.models.detectors.roi_head import Detections


class FakeBranch(nn.Module):
    """Stands in for an OrientedRCNN: one fixed detection at the centre of every tile."""

    def __init__(self, label: int, score: float = 0.9, hbb: bool = False) -> None:
        super().__init__()
        self.hbb = hbb
        self.box_type = "hbb" if hbb else "obb"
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
            c = size / 2
            if self.hbb:
                box = torch.tensor([[c - 5, c - 2, c + 5, c + 2]])
                per_class = box[:, None].repeat(1, 3, 1)
            else:
                box, per_class = torch.tensor([[c, c, 10.0, 4.0, 0.0]]), None
            out.append(
                Detections(
                    box,
                    torch.tensor([self.score]),
                    torch.tensor([self.label]),
                    torch.zeros(1, 3),
                    torch.tensor([0]),
                    per_class,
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


def test_hbb_levels_use_exact_power_of_two_scales() -> None:
    full = FakeBranch(label=1, hbb=True)
    # Width 201: halving as floats gives a 100.5-wide level, an exact scale of 2, so it refines
    # (the OBB pyramid halves integers and does not, see above).
    _hodnet(full, FakeBranch(label=3, hbb=True), exact_scales=True).detect(torch.zeros(3, 150, 201))
    assert len(full.tiles) == 4 + 4 * 4


@pytest.mark.parametrize(
    ("batch_size", "large_side", "refined"),
    [(4, None, 1), (2, None, 2), (1, None, 4), (4, 180, 4)],
)
def test_refine_last_tile_only(batch_size: int, large_side: int | None, refined: int) -> None:
    full = FakeBranch(label=1, hbb=True)
    _hodnet(
        full,
        FakeBranch(label=3, hbb=True),
        refine_last_tile_only=True,
        tile_batch_size=batch_size,
        large_image_side=large_side,
    ).detect(torch.zeros(3, 150, 200))
    # Four half-resolution tiles; only the last of each batch is checked.
    assert len(full.tiles) == 4 + 4 * refined


def test_hbb_boxes_and_per_class_boxes_are_shifted_and_scaled() -> None:
    full, coarse = FakeBranch(label=2, hbb=True), FakeBranch(label=3, hbb=True)
    det = _hodnet(full, coarse, refine_classes=None, merge_iou=0.99).detect(
        torch.zeros(3, 150, 200)
    )
    assert det.boxes_per_class is not None
    boxes = {tuple(round(v) for v in b.tolist()) for b in det.boxes}
    assert (54, 60, 74, 68) in boxes  # level-1 tile (0, 0): (27, 30, 37, 34) * 2
    assert (108, 120, 148, 136) in boxes  # level-2 tile: (27, 30, 37, 34) * 4
    assert (91, 94, 101, 98) in boxes  # refinement tile at (64, 64): + 64
    torch.testing.assert_close(det.boxes_per_class[:, 1], det.boxes)


def test_merge_detections_of_horizontal_boxes() -> None:
    box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    parts = [
        Detections(box, torch.tensor([s]), torch.tensor([c]), torch.zeros(1, 3),
                   torch.tensor([0]), box[:, None].repeat(1, 3, 1))
        for s, c in ((0.9, 1), (0.8, 1), (0.7, 2), (0.6, 1))
    ]  # fmt: skip
    parts[3] = parts[3].index(torch.tensor([0]))
    parts[3].boxes = parts[3].boxes + 20  # disjoint: survives
    merged = merge_detections(parts, 0.4)
    assert merged.scores.tolist() == pytest.approx([0.9, 0.7, 0.6])
    assert merged.boxes_per_class is not None and merged.boxes_per_class.shape == (3, 3, 4)


def test_config_defaults_to_the_box_type() -> None:
    obb = HODNet(cast(OrientedRCNN, FakeBranch(label=1)), cast(OrientedRCNN, FakeBranch(label=1)))
    assert obb.config == HODNetConfig()
    hbb = FakeBranch(label=1, hbb=True)
    assert HODNet(cast(OrientedRCNN, hbb), cast(OrientedRCNN, hbb)).config == HBB_HODNET
    with pytest.raises(ValueError, match="mix box types"):
        HODNet(cast(OrientedRCNN, hbb), cast(OrientedRCNN, FakeBranch(label=1)))


def test_detect_patches_runs_every_full_resolution_window_without_merging() -> None:
    full, coarse = FakeBranch(label=2), FakeBranch(label=3)
    windows, dets = _hodnet(full, coarse).detect_patches(torch.zeros(3, 100, 150), size=64, gap=16)
    # x starts 0, 48, 86 and y starts 0, 36, column by column, all at full resolution.
    assert windows[:, :2].tolist() == [[0, 0], [0, 36], [48, 0], [48, 36], [86, 0], [86, 36]]
    assert len(full.tiles) == 6 and not coarse.tiles
    assert [len(d) for d in dets] == [1] * 6
    centres = [d.boxes[0, :2].tolist() for d in dets]
    assert centres == [[x + 32, y + 32] for x, y in windows[:, :2].tolist()]


def test_detect_patches_pads_with_the_split_tool_value() -> None:
    full, coarse = FakeBranch(label=2), FakeBranch(label=3)
    image = torch.full((3, 40, 50), 7.0)
    windows, _ = _hodnet(full, coarse).detect_patches(image, size=64, gap=16)
    assert windows.tolist() == [[0, 0, 64, 64]]
    tile = full.tiles[0]
    assert torch.equal(tile[:, :40, :50], image)
    torch.testing.assert_close(tile[:, 50, 60], torch.tensor(SPLIT_PADDING))
