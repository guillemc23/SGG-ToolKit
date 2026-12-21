"""Tests for ``eosgg sgg`` on a tiny RPCM checkpoint (legacy key layout, random weights)."""

import json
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


def _hbb_checkpoint(path: Path) -> Path:
    """The RPCM checkpoint with a horizontal-box (Faster R-CNN) HOD-Net and HBB PPG."""
    checkpoint = torch.load(_rpcm_checkpoint(path), weights_only=True)
    state = checkpoint["state_dict"]
    gen = torch.Generator().manual_seed(3)
    for suffix in ("", "_d2"):
        # 4 deltas per anchor; a class-specific regressor with 4 outputs per class.
        state[f"rpn_head{suffix}.rpn_reg.weight"] = torch.randn(12, 16, 1, 1, generator=gen) * 0.01
        state[f"rpn_head{suffix}.rpn_reg.bias"] = torch.zeros(12)
        state[f"roi_head{suffix}.bbox_head.fc_reg.weight"] = (
            torch.randn(20, 32, generator=gen) * 0.01
        )
        state[f"roi_head{suffix}.bbox_head.fc_reg.bias"] = torch.zeros(20)
    for key in [k for k in state if k.startswith("roi_heads.relation.CF.")]:
        state[key.replace(".CF.", ".CF_HBB.")] = state[key] + 1  # told apart from the OBB PPG
    torch.save(checkpoint, path)
    return path


def test_hbb_convert_and_predict(tmp_path: Path) -> None:
    source = _hbb_checkpoint(tmp_path / "hbb.pth")
    cache = _annotations(tmp_path)
    converted = tmp_path / "hbb.pt"
    args = ["sgg", "convert", str(source), str(converted), "--annotations", str(cache),
            "--task", "sgcls"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "hbb boxes" in result.output
    model, _, _ = load_sgg(converted)
    assert model.box_type == "hbb" and model.relation.config.rpcm.gcn_steps == 4
    raw = torch.load(source, weights_only=True)["state_dict"]
    hbb_ppg = raw["roi_heads.relation.CF_HBB.model1.encoder.0.weight"]
    encoder = model.relation.ppg.model1.encoder[0]
    assert isinstance(encoder, torch.nn.Linear)
    assert torch.equal(encoder.weight, hbb_ppg)

    out = tmp_path / "graphs"
    args = ["sgg", "predict", str(converted), str(tmp_path), "--annotations", str(cache),
            "--image", "0001.png", "--output", str(out), "--device", "cpu",
            "--min-side", "2"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    graph = torch.load(out / "0001.pt", weights_only=True)
    assert graph["objects"].tolist() == [0, 1, 2]  # the 1-pixel-wide box is dropped
    expected = torch.tensor(
        [[10.0, 10.0, 40.0, 25.0], [50.0, 30.0, 90.0, 50.0], [20.0, 50.0, 35.0, 75.0]]
    )
    assert torch.equal(graph["boxes"], expected)  # the enclosing boxes of the polygons


def test_hbb_sgdet_predict_matches_ground_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _hbb_checkpoint(tmp_path / "hbb.pth")
    cache = _annotations(tmp_path)
    converted = tmp_path / "hbb_sgdet.pt"
    args = ["sgg", "convert", str(source), str(converted), "--annotations", str(cache),
            "--task", "sgdet"]  # fmt: skip
    assert runner.invoke(app, args).exit_code == 0
    model, _, _ = load_sgg(converted)
    assert model.relation.config.max_pairs == 10_000 and not model.relation.config.semantic_filter

    boxes = torch.tensor([[10.0, 10.0, 40.0, 25.0], [52.0, 31.0, 90.0, 52.0]])

    def detect(self: HODNet, image: torch.Tensor, size_divisor: int = 1) -> Detections:
        logits = torch.zeros(2, len(CLASSES) + 1)
        logits[0, 1], logits[1, 3] = 4.0, 4.0
        per_class = boxes[:, None].repeat(1, len(CLASSES) + 1, 1)
        return Detections(
            boxes, torch.tensor([0.9, 0.8]), torch.tensor([1, 3]), logits, torch.arange(2),
            boxes_per_class=per_class,
        )  # fmt: skip

    monkeypatch.setattr(HODNet, "detect", detect)
    seen: list[torch.Tensor] = []
    original = RelationHead.select_pairs

    def select_pairs(self: RelationHead, boxes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        seen.append(labels.clone())
        return original(self, boxes, labels)

    monkeypatch.setattr(RelationHead, "select_pairs", select_pairs)
    out = tmp_path / "graphs"
    base = ["sgg", "predict", str(converted), str(tmp_path), "--annotations", str(cache),
            "--image", "0001.png", "--output", str(out), "--device", "cpu"]  # fmt: skip
    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    assert "2 detections, 2 pairs" in result.output
    # Ground-truth classes of the matched annotated boxes (objects 0 and 1: classes 1 and 2).
    assert seen[-1].tolist() == [1, 2]
    assert runner.invoke(app, [*base, "--no-gt-filter"]).exit_code == 0
    assert seen[-1].tolist() == [1, 3]  # the predicted classes
    graph = torch.load(out / "0001.pt", weights_only=True)
    assert torch.equal(graph["boxes"], boxes)


def test_predict_split_then_evaluate(tmp_path: Path) -> None:
    source = _rpcm_checkpoint(tmp_path / "rpcm.pth")
    cache = _annotations(tmp_path)
    converted = tmp_path / "sgg.pt"
    args = ["sgg", "convert", str(source), str(converted), "--annotations", str(cache),
            "--task", "predcls"]  # fmt: skip
    assert runner.invoke(app, args).exit_code == 0
    out = tmp_path / "graphs"
    args = ["sgg", "predict", str(converted), str(tmp_path), "--annotations", str(cache),
            "--split", "test", "--output", str(out), "--device", "cpu"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == ["0001.pt"]  # the test split only
    result = runner.invoke(app, [*args, "--skip-existing"])
    assert result.exit_code == 0 and "0001.png" not in result.output

    report = tmp_path / "metrics.json"
    args = ["sgg", "evaluate", str(out), "--annotations", str(cache), "--split", "test",
            "--k", "1", "--k", "6", "--output", str(report), "--per-predicate"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "HMR" in result.output and "1 images, 0 skipped" in result.output
    metrics = json.loads(report.read_text())
    assert metrics["ks"] == [1, 6] and metrics["num_images"] == 1
    # PredCls ranks all 12 ordered pairs of the 4 objects: K = 6 cannot recall less than K = 1.
    assert metrics["recall"]["6"] >= metrics["recall"]["1"]
    assert set(metrics["predicate_recall"]["6"]) == set(PREDICATES)


def test_evaluate_scores_a_perfect_graph_and_checks_the_split(tmp_path: Path) -> None:
    cache = _annotations(tmp_path)
    out = tmp_path / "graphs"
    out.mkdir()
    corners = torch.tensor(
        [[10, 10, 40, 25], [50, 30, 90, 50], [20, 50, 35, 75], [60, 5, 61, 30]], dtype=torch.float32
    )
    relations = torch.tensor([[0, 1, 1], [2, 1, 2], [1, 0, 3]])
    graph = {"boxes": corners, "labels": torch.tensor([1, 2, 3, 4]),
             "pairs": relations[:, :2], "predicates": relations[:, 2]}  # fmt: skip
    torch.save(graph, out / "0001.pt")
    args = ["sgg", "evaluate", str(out), "--annotations", str(cache), "--k", "3"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    lines = {line.split()[0]: line.split()[1:] for line in result.output.splitlines() if line}
    assert lines["MR"] == ["100.00"] and lines["mMR"] == ["100.00"] and lines["HMR"] == ["100.00"]

    result = runner.invoke(app, [*args, "--split", "train"])
    assert result.exit_code == 1 and "1 missing, 1 from other splits" in result.output
    torch.save(graph, out / "9999.pt")
    result = runner.invoke(app, args)
    assert result.exit_code == 1 and "9999.pt" in result.output


def test_predict_needs_an_image(tmp_path: Path) -> None:
    source = _rpcm_checkpoint(tmp_path / "rpcm.pth")
    cache = _annotations(tmp_path)
    converted = tmp_path / "sgg.pt"
    args = ["sgg", "convert", str(source), str(converted), "--annotations", str(cache),
            "--task", "predcls"]  # fmt: skip
    assert runner.invoke(app, args).exit_code == 0
    args = ["sgg", "predict", str(converted), str(tmp_path), "--annotations", str(cache)]
    result = runner.invoke(app, args)
    assert result.exit_code == 1 and "--image" in result.output
