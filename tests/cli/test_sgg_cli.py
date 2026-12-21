"""Tests for ``eosgg sgg`` on a tiny RPCM checkpoint (legacy key layout, random weights)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from tests.models import detector_fixture as fx
from typer.testing import CliRunner

from eosgg.cli.main import app
from eosgg.data.star_annotations import StarImage, Vocabulary, write_cache
from eosgg.models.detectors.hodnet import HODNet
from eosgg.models.detectors.roi_head import Detections
from eosgg.models.relation.head import RelationHead, RelationHeadConfig
from eosgg.models.relation.rpcm import RPCMConfig
from eosgg.models.sgg import EOSGG_SGG_FORMAT, load_sgg

runner = CliRunner()
CLASSES = ("ship", "boat", "crane", "tank", "dam")
PREDICATES = ("over", "near", "docked at")


def _rpcm_checkpoint(path: Path) -> Path:
    """mmrotate-style RPCM checkpoint: HOD-Net from the detector fixture, a random head."""
    state = {}
    for suffix in ("", "_d2"):
        for component, prefix in (
            ("swin", "backbone"),
            ("fpn", "neck"),
            ("rpn", "rpn_head"),
            ("roi", "roi_head"),
        ):
            state.update({f"{prefix}{suffix}.{k}": v for k, v in fx.state_dict(component).items()})
    channels = fx.config("fpn")["out_channels"]
    width = fx.config("roi")["bbox_head"]["fc_out_channels"]
    rpcm = RPCMConfig(
        num_classes=len(CLASSES),
        num_predicates=len(PREDICATES),
        feature_dim=width,
        hidden_dim=8,
        embed_dim=6,
        word_dim=5,
        mlp_dim=width // 2,
    )
    torch.manual_seed(0)
    head = RelationHead(RelationHeadConfig(rpcm=rpcm, roi_channels=channels, max_pairs=5))
    legacy_names = {"rect_conv.": "union_feature_extractor.rect_conv.", "ppg.": "CF."}
    for key, value in head.state_dict().items():
        if key.startswith("semantic_filter."):
            continue  # not part of the legacy checkpoints
        for new, old in legacy_names.items():
            if key.startswith(new):
                key = old + key[len(new) :]
        state[f"roi_heads.relation.{key}"] = value
    state["roi_heads.relation.predictor.project_head2.layers.0.weight"] = torch.zeros(1)
    state["roi_heads.relation.box_feature_extractor.fc6.weight"] = torch.zeros(1)
    torch.save({"state_dict": state, "meta": {"CLASSES": CLASSES}}, path)
    return path


def _annotations(root: Path) -> Path:
    """Annotation cache of two images saved under ``root``."""
    gen = np.random.default_rng(0)
    images = []
    for i, split in enumerate(("train", "test")):
        name = f"STAR-object/{split}/{i:04d}.png"
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(gen.integers(0, 255, (80, 100, 3), dtype=np.uint8)).save(root / name)
        corners = np.array(
            [
                [10, 10, 40, 10, 40, 25, 10, 25],
                [50, 30, 90, 30, 90, 50, 50, 50],
                [20, 50, 35, 50, 35, 75, 20, 75],
                [60, 5, 61, 5, 61, 30, 60, 30],
            ]
        )
        images.append(
            StarImage(
                image_id=i,
                width=100,
                height=80,
                split=split,  # type: ignore[arg-type]
                file_name=name,
                polygons=corners.astype(np.float64),
                labels=np.array([1, 2, 3, 4]),
                relations=np.array([[0, 1, 1], [2, 1, 2], [1, 0, 3]]),
            )
        )
    vocab = Vocabulary(("__background__", *CLASSES), ("__background__", *PREDICATES))
    path = root / "star_sgg.h5"
    write_cache(vocab, images, path)
    return path


def test_convert_and_predict(tmp_path: Path) -> None:
    source = _rpcm_checkpoint(tmp_path / "rpcm.pth")
    cache = _annotations(tmp_path)
    converted = tmp_path / "sgg.pt"
    result = runner.invoke(
        app,
        [
            "sgg",
            "convert",
            str(source),
            str(converted),
            "--annotations",
            str(cache),
            "--task",
            "sgcls",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "3 allowed class pairs" in result.output
    assert torch.load(converted, weights_only=True, mmap=True)["format"] == EOSGG_SGG_FORMAT
    model, classes, predicates = load_sgg(converted)
    assert model.task == "sgcls" and model.relation.config.rpcm.gcn_steps == 3
    assert classes == list(CLASSES) and predicates == list(PREDICATES)

    out = tmp_path / "graphs"
    args = ["sgg", "predict", str(converted), str(tmp_path), "--annotations", str(cache)]
    args += ["--image", "0001.png", "--output", str(out), "--device", "cpu", "--min-side", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    graph = torch.load(out / "0001.pt", weights_only=True)
    assert graph["objects"].tolist() == [0, 1, 2]  # the 1-pixel-wide box is dropped
    assert graph["pairs"].shape[1] == 2 and graph["predicate_scores"].shape[1] == 4
    assert graph["classes"] == list(CLASSES)


def test_convert_rejects_other_classes_and_predict_unknown_image(tmp_path: Path) -> None:
    source = _rpcm_checkpoint(tmp_path / "rpcm.pth")
    cache = _annotations(tmp_path)
    checkpoint = torch.load(source, weights_only=True)
    checkpoint["meta"]["CLASSES"] = tuple(reversed(CLASSES))
    torch.save(checkpoint, tmp_path / "reordered.pth")
    args = ["sgg", "convert", str(tmp_path / "reordered.pth"), str(tmp_path / "x.pt"),
            "--annotations", str(cache), "--task", "predcls"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "do not match" in result.output

    converted = tmp_path / "sgg.pt"
    args = ["sgg", "convert", str(source), str(converted), "--annotations", str(cache),
            "--task", "predcls"]  # fmt: skip
    assert runner.invoke(app, args).exit_code == 0
    args = ["sgg", "predict", str(converted), str(tmp_path), "--annotations", str(cache),
            "--image", "9999.png"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "9999.png" in result.output


def test_sgdet_convert_and_predict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _rpcm_checkpoint(tmp_path / "rpcm.pth")
    cache = _annotations(tmp_path)
    converted = tmp_path / "sgdet.pt"
    args = ["sgg", "convert", str(source), str(converted), "--annotations", str(cache),
            "--task", "sgdet"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    model, _, _ = load_sgg(converted)
    assert model.task == "sgdet" and model.coarse is not None

    boxes = torch.tensor([[30.0, 20.0, 30.0, 12.0, 0.0], [70.0, 40.0, 30.0, 18.0, 0.2]])

    def detect(self: HODNet, image: torch.Tensor, size_divisor: int = 1) -> Detections:
        logits = torch.zeros(2, len(CLASSES) + 1)
        logits[0, 1], logits[1, 3] = 4.0, 4.0
        return Detections(
            boxes, torch.tensor([0.9, 0.8]), torch.tensor([1, 3]), logits, torch.arange(2)
        )

    monkeypatch.setattr(HODNet, "detect", detect)
    out = tmp_path / "graphs"
    args = ["sgg", "predict", str(converted), str(tmp_path), "--annotations", str(cache),
            "--image", "0001.png", "--output", str(out), "--device", "cpu"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "2 detections, 2 pairs" in result.output
    graph = torch.load(out / "0001.pt", weights_only=True)
    assert graph["objects"].tolist() == [-1, -1]
    assert torch.equal(graph["boxes"], boxes)
