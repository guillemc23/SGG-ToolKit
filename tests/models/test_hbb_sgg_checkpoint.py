"""Parity of the scene graph generator with the real HBB RPCM checkpoints (local only).

Needs the published weights folder (``EOSGG_RPCM_WEIGHTS=/path/to/weights`` holding
``LHBB_RPCM_PredCls.pth``, ``LHBB_RPCM_SGCls.pth`` and ``LHBB_RPCM_SGDet.pth``), the STAR
dataset root (``EOSGG_STAR_ROOT``, the folder holding ``STAR-object``), the annotation cache
``data/processed/star_sgg.h5`` and the fixtures written by
``scripts/legacy/dump_hbb_relation_fixtures.py checkpoint`` (and ``sgdet-checkpoint``) at
``data/processed/hbb_rpcm_<task>_parity_v1.pt``; skipped otherwise.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from eosgg.data.star_annotations import read_cache
from eosgg.models.detectors.roi_head import Detections
from eosgg.models.relation.objects import HBB_SGDET_SCORE_THRESHOLDS, select_detections
from eosgg.models.relation.pairs import allowed_class_pairs
from eosgg.models.relation.rpcm import Task
from eosgg.models.sgg import SceneGraphGenerator, load_rpcm_checkpoint

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
WEIGHTS = os.environ.get("EOSGG_RPCM_WEIGHTS")
STAR = os.environ.get("EOSGG_STAR_ROOT")
FILES = {
    "predcls": "LHBB_RPCM_PredCls.pth",
    "sgcls": "LHBB_RPCM_SGCls.pth",
    "sgdet": "LHBB_RPCM_SGDet.pth",
}


def _available(task: str) -> bool:
    return (
        WEIGHTS is not None
        and STAR is not None
        and (Path(WEIGHTS) / FILES[task]).is_file()
        and (DATA / f"hbb_rpcm_{task}_parity_v1.pt").is_file()
        and (DATA / "star_sgg.h5").is_file()
    )


def _load(task: Task) -> tuple[SceneGraphGenerator, dict[str, Any], torch.Tensor]:
    """The converted model on the best device, the legacy reference and the image pixels."""
    assert WEIGHTS is not None and STAR is not None
    vocab, images = read_cache(DATA / "star_sgg.h5")
    model = load_rpcm_checkpoint(
        Path(WEIGHTS) / FILES[task], task, allowed_class_pairs(images, 48), vocab.classes[1:]
    )
    assert model.box_type == "hbb"
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    data: dict[str, Any] = torch.load(DATA / f"hbb_rpcm_{task}_parity_v1.pt", weights_only=False)
    with Image.open(Path(STAR) / data["meta/image"]) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
    return model, data, pixels


def _no_tf32() -> tuple[bool, bool]:
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    return previous


def _restore(previous: tuple[bool, bool]) -> None:
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous


def _pair_set(pairs: torch.Tensor) -> set[tuple[int, int]]:
    return {(int(s), int(o)) for s, o in pairs.tolist()}


@pytest.mark.parametrize(
    "task",
    [
        pytest.param(t, marks=pytest.mark.skipif(not _available(t), reason="local data missing"))
        for t in ("predcls", "sgcls")
    ],
)
def test_matches_legacy_on_a_test_image(task: Task) -> None:
    model, data, pixels = _load(task)
    gt_boxes, labels = data["gt_boxes"], data["labels"]
    batch, boxes, _ = model.prepare(pixels, gt_boxes)
    assert torch.equal(batch.cpu(), data["input"])  # exact cv2 resize, normalisation, padding
    assert torch.equal(boxes.cpu(), data["boxes"])  # per-axis scale, clipped

    seen: dict[str, torch.Tensor] = {}
    model.relation.predictor.register_forward_pre_hook(lambda m, a: seen.update(pairs=a[4].cpu()))
    previous = _no_tf32()
    try:
        # The legacy evaluation filters pairs by the ground-truth classes, in SGCls too.
        graph = model(pixels, gt_boxes, labels if task == "predcls" else None, labels)
    finally:
        _restore(previous)
    graph = graph.to("cpu")

    assert _pair_set(seen["pairs"]) == _pair_set(data["pairs_final"])
    position = {tuple(p): i for i, p in enumerate(graph.pairs.tolist())}
    rows = torch.tensor([position[tuple(p)] for p in data["result/rel_pair_idxs"].tolist()])
    torch.testing.assert_close(
        graph.predicate_scores[rows], data["result/pred_rel_scores"], atol=5e-5, rtol=1e-4
    )
    assert torch.equal(graph.predicates[rows], data["result/pred_rel_labels"])
    assert torch.equal(graph.labels, data["result/pred_labels"])
    torch.testing.assert_close(graph.scores, data["result/pred_scores"], atol=5e-5, rtol=1e-4)


@pytest.fixture(scope="module")
def sgdet() -> tuple[SceneGraphGenerator, dict[str, Any], torch.Tensor]:
    """The converted SGDet model, the legacy reference and the image pixels."""
    if not _available("sgdet"):
        pytest.skip("local data missing")
    return _load("sgdet")


def _to(det: Detections, device: torch.device | str) -> Detections:
    """Detections on a device."""
    assert det.boxes_per_class is not None
    return Detections(
        boxes=det.boxes.to(device),
        scores=det.scores.to(device),
        labels=det.labels.to(device),
        class_logits=det.class_logits.to(device),
        proposal_index=det.proposal_index.to(device),
        boxes_per_class=det.boxes_per_class.to(device),
    )


def _legacy_detections(data: dict[str, Any], device: torch.device | str) -> Detections:
    """The legacy HOD-Net output as eosgg detections, sorted by decreasing score."""
    dets = data["raw/dets"]
    order = dets[:, 4].argsort(descending=True, stable=True)
    detections = Detections(
        boxes=dets[order, :4],
        scores=dets[order, 4],
        labels=data["raw/labels"][order],
        class_logits=data["raw/logits"][order],
        proposal_index=torch.arange(len(order)),
        boxes_per_class=data["raw/per_class"][order],
    )
    return _to(detections, device)


def test_sgdet_selection_matches_legacy(
    sgdet: tuple[SceneGraphGenerator, dict[str, Any], torch.Tensor],
) -> None:
    _, data, _ = sgdet
    selected = select_detections(
        _legacy_detections(data, torch.device("cpu")), HBB_SGDET_SCORE_THRESHOLDS
    )
    assert selected.boxes_per_class is not None
    assert torch.equal(selected.boxes_per_class, data["det_per_class"])
    assert torch.equal(selected.class_logits, data["det_logits"])
    w, h = data["factors"].tolist()
    scale = torch.tensor([w, h, w, h], dtype=torch.float32)
    torch.testing.assert_close(selected.boxes * scale, data["bbox"])


def test_sgdet_detections_match_legacy(
    sgdet: tuple[SceneGraphGenerator, dict[str, Any], torch.Tensor],
) -> None:
    model, data, pixels = sgdet
    previous = _no_tf32()
    try:
        found = _to(model.detect(pixels), "cpu")
    finally:
        _restore(previous)
    assert found.boxes_per_class is not None
    reference = data["det_per_class"]
    # Match detections by their per-class boxes; allow one near-tie swap, as for the oriented
    # HOD-Net (see test_sgg_checkpoint.py).
    distance = (found.boxes_per_class[:, None] - reference[None]).abs().flatten(2).amax(-1)
    ours_found = distance.min(1).values < 1e-2
    theirs_found = distance.min(0).values < 1e-2
    assert abs(len(found) - len(reference)) <= 1
    assert (~ours_found).sum() <= 1 and (~theirs_found).sum() <= 1
    matched = distance.argmin(1)[ours_found]
    torch.testing.assert_close(
        found.class_logits[ours_found].softmax(1),
        data["det_logits"][matched].softmax(1),
        atol=5e-5,
        rtol=0,
    )


def test_sgdet_relations_match_legacy_on_its_detections(
    sgdet: tuple[SceneGraphGenerator, dict[str, Any], torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data, pixels = sgdet
    device = model.detector.pixel_mean.device
    selected = select_detections(_legacy_detections(data, device), HBB_SGDET_SCORE_THRESHOLDS)
    monkeypatch.setattr(model, "detect", lambda image: selected)
    batch, scaled, _ = model.prepare(pixels, selected.boxes, clip=False)
    assert torch.equal(batch.cpu(), data["input"])
    torch.testing.assert_close(scaled.cpu(), data["bbox"], atol=1e-3, rtol=1e-6)

    seen: dict[str, torch.Tensor] = {}
    model.relation.predictor.register_forward_pre_hook(lambda m, a: seen.update(pairs=a[4].cpu()))
    model.relation.ppg.register_forward_pre_hook(lambda m, a: seen.update(labels=a[1].cpu()))
    previous = _no_tf32()
    try:
        # With the ground truth, PPG reads the matched classes, as the legacy evaluation did.
        graph = model(pixels, data["gt_boxes"], data["gt_labels"]).to("cpu")
    finally:
        _restore(previous)

    assert torch.equal(seen["labels"], data["matched_labels"])
    assert len(data["pairs_all"]) > 10_000  # PPG prunes
    assert _pair_set(seen["pairs"]) == _pair_set(data["pairs_final"])
    torch.testing.assert_close(graph.object_logits, data["refine_logits"], atol=2e-4, rtol=1e-4)
    assert torch.equal(graph.labels, data["result/pred_labels"])
    torch.testing.assert_close(graph.scores, data["result/pred_scores"], atol=5e-5, rtol=1e-4)
    # Legacy reports each detection's box for its final class at the network-input scale.
    w, h = data["factors"].tolist()
    scale = torch.tensor([w, h, w, h], dtype=torch.float32)
    torch.testing.assert_close(graph.boxes * scale, data["result/boxes"])

    position = {tuple(p): i for i, p in enumerate(graph.pairs.tolist())}
    rows = torch.tensor([position[tuple(p)] for p in data["result/rel_pair_idxs"].tolist()])
    expected = data["result/pred_rel_scores"]
    torch.testing.assert_close(graph.predicate_scores[rows], expected, atol=1e-4, rtol=1e-4)
    top = expected[:, 1:].topk(2).values
    decided = top[:, 0] - top[:, 1] > 1e-3  # near ties may flip with the device
    assert torch.equal(graph.predicates[rows][decided], data["result/pred_rel_labels"][decided])
