"""Tests for ``eosgg detector`` on a tiny HOD-Net checkpoint built from the legacy fixture."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from tests.conftest import MiniStar
from tests.models import detector_fixture as fx
from typer.testing import CliRunner

from eosgg.cli.main import app
from eosgg.data.star import ground_truth_boxes
from eosgg.data.star_annotations import StarImage, Vocabulary, read_cache, write_cache
from eosgg.models.convert import EOSGG_HODNET_FORMAT, infer_config, load_hodnet
from eosgg.models.detectors.hodnet import HBB_HODNET

runner = CliRunner()
CLASSES = ("ship", "boat", "crane", "tank", "dam")


def _mmrotate_checkpoint(path: Path, hbb: bool = False) -> Path:
    state = {}
    for suffix in ("", "_d2"):
        for component, prefix in (
            ("swin", "backbone"),
            ("fpn", "neck"),
            ("rpn", "rpn_head"),
            ("roi", "roi_head"),
        ):
            state.update({f"{prefix}{suffix}.{k}": v for k, v in fx.state_dict(component).items()})
        if hbb:  # Faster R-CNN: 4 deltas per anchor, 4 class-specific deltas per class
            gen = torch.Generator().manual_seed(1)
            state[f"rpn_head{suffix}.rpn_reg.weight"] = torch.randn(12, 16, 1, 1, generator=gen)
            state[f"rpn_head{suffix}.rpn_reg.bias"] = torch.zeros(12)
            state[f"roi_head{suffix}.bbox_head.fc_reg.weight"] = torch.randn(20, 32, generator=gen)
            state[f"roi_head{suffix}.bbox_head.fc_reg.bias"] = torch.zeros(20)
    torch.save({"state_dict": state, "meta": {"CLASSES": CLASSES}}, path)
    return path


def test_convert_and_predict(tmp_path: Path) -> None:
    source = _mmrotate_checkpoint(tmp_path / "hodnet_mm.pth")
    converted = tmp_path / "hodnet.pt"
    result = runner.invoke(app, ["detector", "convert", str(source), str(converted)])
    assert result.exit_code == 0, result.output
    stored = torch.load(converted, weights_only=True)
    assert stored["format"] == EOSGG_HODNET_FORMAT and stored["classes"] == list(CLASSES)
    config = infer_config(stored["full"])
    assert config.backbone.embed_dim == 8 and config.backbone.depths == (2, 2, 2, 2)
    assert config.num_classes == 5 and config.roi_fc_channels == 32

    image = tmp_path / "scene.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (96, 120, 3), dtype=np.uint8)).save(
        image
    )
    out = tmp_path / "dets"
    args = [
        "detector",
        "predict",
        str(converted),
        str(image),
        "--output",
        str(out),
        "--device",
        "cpu",
        "--tf32",
    ]
    before = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    # The TF32 switch is process-wide: the command must put it back.
    assert (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) == before
    dets = torch.load(out / "scene.pt", weights_only=True)
    assert dets["boxes"].shape[1] == 5 and dets["class_logits"].shape[1] == 6
    assert dets["classes"] == list(CLASSES)
    result = runner.invoke(app, [*args, "--skip-existing"])
    assert result.exit_code == 0 and "scene.png" not in result.output

    patch_args = [*args[:5], str(tmp_path / "patches"), *args[6:-1]]
    patch_args += ["--patches", "--patch-size", "64", "--patch-gap", "16"]
    result = runner.invoke(app, patch_args)
    assert result.exit_code == 0, result.output
    assert "in 6 patches" in result.output
    dets = torch.load(tmp_path / "patches" / "scene.pt", weights_only=True)
    # 120 x 96: x starts 0, 48, 56 and y starts 0, 32.
    assert dets["patches"][:, :2].tolist() == [
        [0, 0],
        [0, 32],
        [48, 0],
        [48, 32],
        [56, 0],
        [56, 32],
    ]
    assert dets["patch_index"].shape == dets["scores"].shape
    assert dets["patch_index"].tolist() == sorted(dets["patch_index"].tolist())
    assert int(dets["patch_index"].max()) < 6


def test_hbb_convert_and_predict(tmp_path: Path) -> None:
    source = _mmrotate_checkpoint(tmp_path / "hbb_mm.pth", hbb=True)
    converted = tmp_path / "hbb.pt"
    assert runner.invoke(app, ["detector", "convert", str(source), str(converted)]).exit_code == 0
    assert load_hodnet(converted).config == HBB_HODNET

    image = tmp_path / "scene.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (96, 120, 3), dtype=np.uint8)).save(
        image
    )
    out = tmp_path / "dets"
    args = ["detector", "predict", str(converted), str(image), "--output", str(out),
            "--device", "cpu"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    dets = torch.load(out / "scene.pt", weights_only=True)
    assert dets["boxes"].shape[1] == 4
    assert dets["boxes_per_class"].shape == (len(dets["boxes"]), 6, 4)


def test_converted_checkpoint_matches_source(tmp_path: Path) -> None:
    source = _mmrotate_checkpoint(tmp_path / "hodnet_mm.pth")
    converted = tmp_path / "hodnet.pt"
    assert runner.invoke(app, ["detector", "convert", str(source), str(converted)]).exit_code == 0
    a, b = load_hodnet(source), load_hodnet(converted)
    image = torch.randint(0, 256, (3, 90, 110), dtype=torch.uint8)
    det_a, det_b = a.detect(image), b.detect(image)
    torch.testing.assert_close(det_a.boxes, det_b.boxes)
    torch.testing.assert_close(det_a.labels, det_b.labels)


def test_convert_rejects_mismatched_vocabulary(tmp_path: Path, mini_star: MiniStar) -> None:
    mini_star_cache = tmp_path / "star_sgg.h5"
    prepare = ["data", "prepare-annotations", str(mini_star.annotations_zip),
               str(mini_star.dataset_root), "--output", str(mini_star_cache)]  # fmt: skip
    assert runner.invoke(app, prepare).exit_code == 0
    source = _mmrotate_checkpoint(tmp_path / "hodnet_mm.pth")
    result = runner.invoke(
        app,
        [
            "detector",
            "convert",
            str(source),
            str(tmp_path / "out.pt"),
            "--annotations",
            str(mini_star_cache),
        ],
    )
    assert result.exit_code == 1
    assert "do not match" in result.output


def _cache(path: Path) -> Path:
    """Annotation cache: image 0 (train) and image 1 (test), three objects each."""
    polygons = np.array(
        [
            [10, 10, 40, 10, 40, 25, 10, 25],
            [50, 30, 90, 30, 90, 50, 50, 50],
            [20, 50, 35, 50, 35, 75, 20, 75],
        ],
        dtype=np.float64,
    )
    images = [
        StarImage(
            image_id=i,
            width=100,
            height=80,
            split=split,  # type: ignore[arg-type]
            file_name=f"STAR-object/{split}/{i:04d}.png",
            polygons=polygons,
            labels=np.array([1, 1, 2]),
            relations=np.zeros((0, 3), dtype=np.int64),
        )
        for i, split in enumerate(("train", "test"))
    ]
    write_cache(Vocabulary(("__background__", *CLASSES), ("__background__", "over")), images, path)
    return path


def test_evaluate(tmp_path: Path) -> None:
    cache = _cache(tmp_path / "star.h5")
    record = read_cache(cache)[1][1]
    out = tmp_path / "dets"
    out.mkdir()
    gt = ground_truth_boxes(record, "obb")
    # Both ships found (one twice, the duplicate scoring lowest), the boat labelled a crane.
    boxes = torch.cat((gt, gt[:1]))
    torch.save(
        {"boxes": boxes, "labels": torch.tensor([1, 1, 3, 1]),
         "scores": torch.tensor([0.9, 0.8, 0.7, 0.6])},
        out / "0001.pt",
    )  # fmt: skip
    report = tmp_path / "map.json"
    args = ["detector", "evaluate", str(out), "--annotations", str(cache), "--split", "test",
            "--output", str(report)]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    metrics = json.loads(report.read_text())
    assert metrics["classes"]["ship"] == {"ap": 1.0, "recall": 1.0, "num_gts": 2, "num_dets": 3}
    assert metrics["classes"]["boat"]["ap"] == 0.0 and metrics["classes"]["crane"]["num_gts"] == 0
    assert metrics["mean_ap"] == 0.5  # ship and boat have ground truth
    assert "mAP" in result.output and "50.00" in result.output

    hbb = ground_truth_boxes(record, "hbb")
    torch.save({"boxes": hbb, "labels": torch.tensor([1, 1, 2]), "scores": torch.ones(3)},
               out / "0001.pt")  # fmt: skip
    result = runner.invoke(app, [*args, "--mode", "area"])
    assert result.exit_code == 0 and json.loads(report.read_text())["mean_ap"] == 1.0
    result = runner.invoke(app, [*args[:-2], "--split", "train"])
    assert result.exit_code == 1 and "do not cover the train split" in result.output


def test_evaluate_patches(tmp_path: Path) -> None:
    cache = _cache(tmp_path / "star.h5")
    record = read_cache(cache)[1][1]
    gt = ground_truth_boxes(record, "obb")
    out = tmp_path / "dets"
    out.mkdir()
    # Ship 0 and the boat lie in patch 0, ship 1 in patch 1 (only 25% of it is in patch 0).
    # Patch 1 also finds ship 0, which is not its object: a false positive ranked second.
    torch.save(
        {
            "boxes": torch.stack((gt[0], gt[2], gt[1], gt[0])),
            "labels": torch.tensor([1, 2, 1, 1]),
            "scores": torch.tensor([0.9, 0.7, 0.8, 0.85]),
            "patches": torch.tensor([[0, 0, 60, 80], [40, 0, 100, 80]]),
            "patch_index": torch.tensor([0, 0, 1, 1]),
        },
        out / "0001.pt",
    )
    report = tmp_path / "map.json"
    args = ["detector", "evaluate", str(out), "--annotations", str(cache), "--split", "test",
            "--output", str(report)]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "2 patches" in result.output and "from 1 images" in result.output
    metrics = json.loads(report.read_text())
    assert metrics["patches"] is True and metrics["iof_threshold"] == 0.7
    ship = metrics["classes"]["ship"]
    assert ship["num_gts"] == 2 and ship["recall"] == 1.0
    # 11-point AP: precision 1 up to recall 0.5, then 2/3.
    assert ship["ap"] == pytest.approx((6 + 5 * 2 / 3) / 11)
    assert metrics["classes"]["boat"]["ap"] == 1.0

    # With a lower IoF, ship 1 also belongs to patch 0, where it is missed.
    result = runner.invoke(app, [*args, "--iof-threshold", "0.2"])
    assert result.exit_code == 0, result.output
    ship = json.loads(report.read_text())["classes"]["ship"]
    assert ship["num_gts"] == 3 and ship["recall"] == pytest.approx(2 / 3)

    torch.save({"boxes": gt, "labels": torch.tensor([1, 1, 2]), "scores": torch.ones(3)},
               out / "0000.pt")  # fmt: skip
    result = runner.invoke(app, ["detector", "evaluate", str(out), "--annotations", str(cache)])
    assert result.exit_code == 1 and "mixes whole-image and patch detections" in result.output
