"""Tests for ``eosgg detector`` on a tiny HOD-Net checkpoint built from the legacy fixture."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tests.conftest import MiniStar
from tests.models import detector_fixture as fx
from typer.testing import CliRunner

from eosgg.cli.main import app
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
