"""Parity of the scene graph generator with the real RPCM checkpoints (local only).

Needs the published weights folder (``EOSGG_RPCM_WEIGHTS=/path/to/weights`` holding
``LOBB_RPCM_PredCls.pth``, ``LOBB_RPCM_SGCls.pth`` and ``LOBB_RPCM_SGDet.pth``), the STAR
dataset root (``EOSGG_STAR_ROOT``, the folder holding ``STAR-object``), the annotation cache
``data/processed/star_sgg.h5`` and the fixtures written by
``scripts/legacy/dump_relation_fixtures.py checkpoint`` (and ``sgdet-checkpoint``) at
``data/processed/rpcm_<task>_parity_v1.pt``; skipped otherwise.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eosgg.data.star_annotations import read_cache
from eosgg.models.detectors.roi_head import Detections
from eosgg.models.relation.pairs import allowed_class_pairs
from eosgg.models.relation.rpcm import Task
from eosgg.models.sgg import SceneGraphGenerator, load_rpcm_checkpoint

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
WEIGHTS = os.environ.get("EOSGG_RPCM_WEIGHTS")
STAR = os.environ.get("EOSGG_STAR_ROOT")
FILES = {
    "predcls": "LOBB_RPCM_PredCls.pth",
    "sgcls": "LOBB_RPCM_SGCls.pth",
    "sgdet": "LOBB_RPCM_SGDet.pth",
}


def _available(task: str) -> bool:
    return (
        WEIGHTS is not None
        and STAR is not None
        and (Path(WEIGHTS) / FILES[task]).is_file()
        and (DATA / f"rpcm_{task}_parity_v1.pt").is_file()
        and (DATA / "star_sgg.h5").is_file()
    )


@pytest.mark.parametrize(
    "task",
    [
        pytest.param(t, marks=pytest.mark.skipif(not _available(t), reason="local data missing"))
        for t in ("predcls", "sgcls")
    ],
)
def test_matches_legacy_on_a_test_image(task: Task) -> None:
    assert WEIGHTS is not None and STAR is not None
    vocab, images = read_cache(DATA / "star_sgg.h5")
    model = load_rpcm_checkpoint(
        Path(WEIGHTS) / FILES[task], task, allowed_class_pairs(images, 48), vocab.classes[1:]
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    data = torch.load(DATA / f"rpcm_{task}_parity_v1.pt", weights_only=False)
    with Image.open(Path(STAR) / data["meta/image"]) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)

    batch, boxes, _ = model.prepare(pixels, data["gt_obb"])
    assert torch.equal(batch.cpu(), data["input"])  # exact cv2 resize, normalisation, padding
    assert torch.equal(boxes.cpu(), data["boxes"])

    seen: dict[str, torch.Tensor] = {}
    model.relation.predictor.register_forward_pre_hook(lambda m, a: seen.update(pairs=a[4].cpu()))
    labels = data["labels"]
    tf32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # The legacy evaluation filters pairs by the ground-truth classes, in SGCls too.
        graph = model(pixels, data["gt_obb"], labels if task == "predcls" else None, labels)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
    graph = graph.to("cpu")

    # Same 10,000 pairs out of PPG (their order may differ between devices on near ties).
    expected_pairs = data["pairs_final"]
    assert {tuple(p) for p in seen["pairs"].tolist()} == {tuple(p) for p in expected_pairs.tolist()}
    # Measured on an RTX GPU: labels identical, probabilities within 8e-6.
    position = {tuple(p): i for i, p in enumerate(graph.pairs.tolist())}
    rows = torch.tensor([position[tuple(p)] for p in data["result/rel_pair_idxs"].tolist()])
    torch.testing.assert_close(
        graph.predicate_scores[rows], data["result/pred_rel_scores"], atol=5e-5, rtol=1e-4
    )
    assert torch.equal(graph.predicates[rows], data["result/pred_rel_labels"])
    assert torch.equal(graph.labels, data["result/pred_labels"])
    torch.testing.assert_close(graph.scores, data["result/pred_scores"], atol=5e-5, rtol=1e-4)


@pytest.fixture(scope="module")
def sgdet() -> tuple[SceneGraphGenerator, dict[str, torch.Tensor], torch.Tensor]:
    """The converted SGDet model, the legacy reference and the image pixels."""
    if not _available("sgdet"):
        pytest.skip("local data missing")
    assert WEIGHTS is not None and STAR is not None
    vocab, images = read_cache(DATA / "star_sgg.h5")
    model = load_rpcm_checkpoint(
        Path(WEIGHTS) / FILES["sgdet"], "sgdet", allowed_class_pairs(images, 48), vocab.classes[1:]
    )
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(DATA / "rpcm_sgdet_parity_v1.pt", weights_only=False)
    with Image.open(Path(STAR) / data["meta/image"]) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
    return model, data, pixels


def _no_tf32() -> tuple[bool, bool]:
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    return previous


def test_sgdet_detections_match_legacy(
    sgdet: tuple[SceneGraphGenerator, dict[str, torch.Tensor], torch.Tensor],
) -> None:
    model, data, pixels = sgdet
    previous = _no_tf32()
    try:
        found = model.detect(pixels)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous
    boxes, logits = found.boxes.cpu(), found.class_logits.cpu()
    reference = data["det_boxes"]
    # Measured on test image 0701: on CPU the 206 detections are identical, in order (boxes
    # within 2.5e-4 px, scores within 5e-6). On an RTX GPU one class-2 detection at score 0.43
    # is swapped for another at 0.37 (a near tie upstream, in the oriented RPN); the other 205
    # match within 7e-4 px and 1.7e-5 in score. So match detections by box and allow that swap.
    # (Exact max-abs distance: ``torch.cdist`` loses ~0.5 px at these coordinates.)
    distance = (boxes[:, None] - reference[None]).abs().amax(-1)
    ours_found = distance.min(1).values < 1e-2
    theirs_found = distance.min(0).values < 1e-2
    assert abs(len(boxes) - len(reference)) <= 1
    assert (~ours_found).sum() <= 1 and (~theirs_found).sum() <= 1
    matched = distance.argmin(1)[ours_found]
    torch.testing.assert_close(
        logits[ours_found].softmax(1), data["det_logits"][matched].softmax(1), atol=5e-5, rtol=0
    )


def test_sgdet_relations_match_legacy_on_its_detections(
    sgdet: tuple[SceneGraphGenerator, dict[str, torch.Tensor], torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data, pixels = sgdet
    device = model.detector.pixel_mean.device
    boxes, logits = data["det_boxes"].to(device), data["det_logits"].to(device)
    labels = logits[:, 1:].argmax(1) + 1
    legacy = Detections(
        boxes=boxes,
        scores=logits.softmax(1).gather(1, labels[:, None])[:, 0],
        labels=labels,
        class_logits=logits,
        proposal_index=torch.arange(len(boxes), device=device),
    )
    monkeypatch.setattr(model, "detect", lambda image: legacy)
    batch, scaled, _ = model.prepare(pixels, boxes)
    assert torch.equal(batch.cpu(), data["input"])
    torch.testing.assert_close(scaled.cpu(), data["bbox"], atol=1e-3, rtol=1e-6)

    seen: dict[str, torch.Tensor] = {}
    model.relation.predictor.register_forward_pre_hook(lambda m, a: seen.update(pairs=a[4].cpu()))
    previous = _no_tf32()
    try:
        graph = model(pixels).to("cpu")
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous

    # No pair filter in the legacy SGDet script: all N * (N - 1) ordered pairs.
    assert {tuple(p) for p in seen["pairs"].tolist()} == {
        tuple(p) for p in data["pairs_final"].tolist()
    }
    torch.testing.assert_close(graph.object_logits, data["refine_logits"], atol=2e-4, rtol=1e-4)
    # Legacy reports boxes at the network-input scale, eosgg in image pixels.
    assert torch.equal(graph.boxes, data["det_boxes"])

    # The detector emits some proposals once per class (identical boxes and logits). Their
    # refined probabilities tie to ~1e-6, so which copy the greedy class NMS reaches first (and
    # so which classes the copies end up with) is rounding noise, in legacy as here: check the
    # tie, and compare the labels of every other detection.
    same = (data["det_boxes"][:, None] == data["det_boxes"][None]).all(-1)
    same.fill_diagonal_(False)
    duplicate = same.any(1)
    probabilities = graph.object_logits.softmax(1)
    for i, j in same.triu(1).nonzero().tolist():
        torch.testing.assert_close(probabilities[i], probabilities[j], atol=1e-5, rtol=0)
    assert torch.equal(graph.labels[~duplicate], data["result/pred_labels"][~duplicate])
    clean = ~duplicate
    torch.testing.assert_close(
        graph.scores[clean], data["result/pred_scores"][clean], atol=5e-5, rtol=1e-4
    )

    # Predicates read those labels (word embeddings, frequency bias), so compare the pairs
    # between other detections: probabilities within 2.1e-5 measured on CPU.
    position = {tuple(p): i for i, p in enumerate(graph.pairs.tolist())}
    pairs = data["result/rel_pair_idxs"]
    keep = clean[pairs[:, 0]] & clean[pairs[:, 1]]
    rows = torch.tensor([position[tuple(p)] for p in pairs[keep].tolist()])
    expected = data["result/pred_rel_scores"][keep]
    torch.testing.assert_close(graph.predicate_scores[rows], expected, atol=1e-4, rtol=1e-4)
    top = expected[:, 1:].topk(2).values
    decided = top[:, 0] - top[:, 1] > 1e-3  # near ties may flip with the device
    assert torch.equal(
        graph.predicates[rows][decided], data["result/pred_rel_labels"][keep][decided]
    )
