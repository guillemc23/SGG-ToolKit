from pathlib import Path

import pytest
import torch
from PIL import Image
from tests.conftest import MiniStar
from torch.utils.data import DataLoader
from torchgeo.datamodules.utils import collate_fn_detection
from torchgeo.datasets import NonGeoDataset

from eosgg.data.star import (
    STAR,
    STARTiles,
    export_tiles,
    ground_truth_boxes,
    load_rgb,
    tile_file_name,
)
from eosgg.data.star_annotations import load_star_annotations, read_cache, write_cache
from eosgg.ops.obb import obb2hbb


@pytest.fixture(scope="module")
def cache(mini_star: MiniStar, tmp_path_factory: pytest.TempPathFactory) -> Path:
    vocab, images = load_star_annotations(mini_star.annotations_dir, mini_star.dataset_root)
    path = tmp_path_factory.mktemp("cache") / "star_sgg.h5"
    write_cache(vocab, images, path)
    return path


def test_star_is_torchgeo_dataset(mini_star: MiniStar, cache: Path) -> None:
    ds = STAR(mini_star.dataset_root, cache, split="train")
    assert isinstance(ds, NonGeoDataset)
    assert len(ds) == 1
    assert ds.classes == ("__background__", "ship", "dock", "car")
    assert len(ds.predicates) == 4


def test_star_sample(mini_star: MiniStar, cache: Path) -> None:
    sample = STAR(mini_star.dataset_root, cache, split="train")[0]
    assert sample["image"].shape == (3, 48, 64)
    assert sample["image"].dtype == torch.float32
    assert sample["image"][:, 0, 0].tolist() == [255.0, 0.0, 0.0]
    assert sample["bbox_xywha"].shape == (3, 5)
    assert sample["bbox"].shape == (3, 8)
    torch.testing.assert_close(sample["bbox_xyxy"][0], torch.tensor([4.0, 4.0, 24.0, 12.0]))
    torch.testing.assert_close(sample["bbox_xyxy"], obb2hbb(sample["bbox_xywha"]))
    assert sample["label"].tolist() == [1, 2, 3]
    assert sample["relation"].tolist() == [[0, 1, 1], [2, 1, 3]]
    assert int(sample["image_id"]) == 0


def test_star_without_images(mini_star: MiniStar, cache: Path) -> None:
    sample = STAR(mini_star.dataset_root, cache, split="test", load_image=False)[0]
    assert "image" not in sample
    # A skewed quad gets its minimum-area rectangle.
    assert sample["bbox_xywha"][0, 2] >= sample["bbox_xywha"][0, 3]


def test_star_index_error(mini_star: MiniStar, cache: Path) -> None:
    with pytest.raises(IndexError):
        STAR(mini_star.dataset_root, cache, split="val")[5]


def test_star_transforms(mini_star: MiniStar, cache: Path) -> None:
    def mark(sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sample["marked"] = torch.tensor(1)
        return sample

    sample = STAR(mini_star.dataset_root, cache, split="val", transforms=mark)[0]
    assert "marked" in sample


def test_tiles_index(mini_star: MiniStar, cache: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8, iof_thr=0.5)
    # 64 x 48 image, 32 px tiles with 8 px overlap: x starts 0, 24, 32; y starts 0, 16.
    windows = sorted(entry.window for entry in ds.tiles)
    assert windows == sorted((x, y, x + 32, y + 32) for x in (0, 24, 32) for y in (0, 16))
    assert len(ds) == 6


def test_tiles_sample(mini_star: MiniStar, cache: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8, iof_thr=0.5)
    index = next(i for i, entry in enumerate(ds.tiles) if entry.window == (32, 16, 64, 48))
    sample = ds[index]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["window"].tolist() == [32, 16, 64, 48]
    # Only the car (50..56, 30..34) is fully inside; the dock (2..42) is mostly outside.
    assert sample["label"].tolist() == [3]
    torch.testing.assert_close(sample["bbox_xyxy"], torch.tensor([[18.0, 14.0, 24.0, 18.0]]))
    assert sample["truncated"].tolist() == [False]
    assert sample["relation"].shape == (0, 3)


def test_tiles_keep_relations_inside(mini_star: MiniStar, cache: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8, iof_thr=0.3)
    sample = ds[next(i for i, e in enumerate(ds.tiles) if e.window == (0, 0, 32, 32))]
    # Ship (4..24) is inside, the dock (2..42) is 75% inside: the docking relation survives.
    assert sample["label"].tolist() == [1, 2]
    assert sample["relation"].tolist() == [[0, 1, 1]]
    assert sample["truncated"].tolist() == [False, True]


def test_tiles_pad_small_images(mini_star: MiniStar, cache: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="val", size=64, gap=8)
    sample = ds[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["image"][:, 50:, 50:].abs().sum() == 0  # zero padding past the 40 px image


def test_tiles_skip_empty(mini_star: MiniStar, cache: Path) -> None:
    every = STARTiles(mini_star.dataset_root, cache, split="train", size=16, gap=0)
    nonempty = STARTiles(
        mini_star.dataset_root, cache, split="train", size=16, gap=0, skip_empty=True
    )
    assert len(nonempty) < len(every)
    assert all(entry.object_index.numel() > 0 for entry in nonempty.tiles)


def test_tiles_read_prepared_files(mini_star: MiniStar, cache: Path, tmp_path: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8, tile_dir=tmp_path)
    path = ds.tile_path(0)
    assert path is not None
    assert path.name == tile_file_name(0, ds.tiles[0].window)
    path.parent.mkdir(parents=True)
    Image.new("RGB", (32, 32), (7, 8, 9)).save(path)
    assert ds[0]["image"][:, 5, 5].tolist() == [7.0, 8.0, 9.0]


def test_tiles_work_with_torchgeo_collate(mini_star: MiniStar, cache: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8)
    batch = next(iter(DataLoader(ds, batch_size=3, collate_fn=collate_fn_detection)))
    assert batch["image"].shape == (3, 3, 32, 32)
    assert len(batch["bbox_xyxy"]) == 3
    assert len(batch["label"]) == 3


def test_load_rgb_window_pads(mini_star: MiniStar) -> None:
    path = next((mini_star.dataset_root / "STAR-object" / "val").glob("*/*.png"))
    crop = load_rgb(path, (30, 30, 50, 50))
    assert crop.shape == (3, 20, 20)
    assert crop[:, 15, 15].abs().sum() == 0


def test_export_tiles(mini_star: MiniStar, cache: Path, tmp_path: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8, tile_dir=tmp_path)
    calls: list[tuple[int, int]] = []
    assert export_tiles(ds, progress=lambda done, total: calls.append((done, total))) == len(ds)
    assert calls == [(1, 1)]
    assert export_tiles(ds) == 0  # already there
    assert export_tiles(ds, overwrite=True) == len(ds)
    cropped = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8)
    for i in range(len(ds)):
        path = ds.tile_path(i)
        assert path is not None and path.exists()
        assert torch.equal(ds[i]["image"], cropped[i]["image"])


def test_export_tiles_parallel_and_skip_empty(
    mini_star: MiniStar, cache: Path, tmp_path: Path
) -> None:
    ds = STARTiles(
        mini_star.dataset_root,
        cache,
        split="train",
        size=16,
        gap=0,
        skip_empty=True,
        tile_dir=tmp_path,
    )
    assert export_tiles(ds, workers=2, compress_level=0) == len(ds)
    assert len(list((tmp_path / "train").glob("*.png"))) == len(ds)
    with pytest.raises(ValueError, match="workers"):
        export_tiles(ds, workers=0)


def test_export_tiles_needs_tile_dir(mini_star: MiniStar, cache: Path) -> None:
    ds = STARTiles(mini_star.dataset_root, cache, split="train", size=32, gap=8)
    with pytest.raises(ValueError, match="tile_dir"):
        export_tiles(ds)


def test_ground_truth_boxes(mini_star: MiniStar, cache: Path) -> None:
    sample = STAR(mini_star.dataset_root, cache, split="train", load_image=False)[0]
    _, images = read_cache(cache)
    image = next(im for im in images if im.image_id == int(sample["image_id"]))
    torch.testing.assert_close(ground_truth_boxes(image, "obb"), sample["bbox_xywha"])
    hbb = ground_truth_boxes(image, "hbb")
    corners = torch.from_numpy(image.polygons).float().reshape(-1, 4, 2)
    torch.testing.assert_close(hbb[:, :2], corners.amin(dim=1))
    torch.testing.assert_close(hbb[:, 2:], corners.amax(dim=1))
