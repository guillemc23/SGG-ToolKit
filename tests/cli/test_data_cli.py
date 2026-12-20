from pathlib import Path

from tests.conftest import MiniStar
from typer.testing import CliRunner

from eosgg import __version__
from eosgg.cli.main import app
from eosgg.data.star_annotations import read_cache

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_prepare_annotations_and_tiles(mini_star: MiniStar, tmp_path: Path) -> None:
    cache = tmp_path / "star_sgg.h5"
    result = runner.invoke(
        app,
        [
            "data",
            "prepare-annotations",
            str(mini_star.annotations_zip),
            str(mini_star.dataset_root),
            "--output",
            str(cache),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "train: 1 images, 3 objects, 2 relations" in result.output
    vocab, images = read_cache(cache)
    assert vocab.num_classes == 3
    assert len(images) == 3

    tiles = tmp_path / "tiles"
    result = runner.invoke(
        app,
        [
            "data",
            "prepare-tiles",
            str(mini_star.dataset_root),
            str(cache),
            str(tiles),
            "--split",
            "train",
            "--size",
            "32",
            "--gap",
            "8",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "train: 6 tiles, 6 written" in result.output
    sparse = tmp_path / "sparse"
    result = runner.invoke(
        app,
        [
            "data",
            "prepare-tiles",
            str(mini_star.dataset_root),
            str(cache),
            str(sparse),
            "--split",
            "train",
            "--size",
            "16",
            "--gap",
            "0",
            "--skip-empty",
            "--workers",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert 0 < len(list((sparse / "train").glob("*.png"))) < 12
    assert len(list((tiles / "train").glob("*.png"))) == 6


def test_prepare_annotations_keep_everything(mini_star: MiniStar, tmp_path: Path) -> None:
    cache = tmp_path / "all.h5"
    result = runner.invoke(
        app,
        [
            "data",
            "prepare-annotations",
            str(mini_star.annotations_dir),
            str(mini_star.dataset_root),
            "--output",
            str(cache),
            "--keep-duplicates",
            "--keep-self-relations",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "train: 1 images, 3 objects, 4 relations" in result.output


def test_prepare_tiles_rejects_unknown_split(mini_star: MiniStar, tmp_path: Path) -> None:
    cache = tmp_path / "c.h5"
    runner.invoke(
        app,
        [
            "data",
            "prepare-annotations",
            str(mini_star.annotations_dir),
            str(mini_star.dataset_root),
            "--output",
            str(cache),
        ],
    )
    result = runner.invoke(
        app,
        [
            "data",
            "prepare-tiles",
            str(mini_star.dataset_root),
            str(cache),
            str(tmp_path / "t"),
            "--split",
            "dev",
        ],
    )
    assert result.exit_code == 2
    assert "unknown split" in result.output
