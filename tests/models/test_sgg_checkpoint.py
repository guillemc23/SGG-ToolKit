"""Parity of the scene graph generator with the real RPCM checkpoints (local only).

Needs the published weights folder (``EOSGG_RPCM_WEIGHTS=/path/to/weights`` holding
``LOBB_RPCM_PredCls.pth`` and ``LOBB_RPCM_SGCls.pth``), the STAR dataset root
(``EOSGG_STAR_ROOT``, the folder holding ``STAR-object``), the annotation cache
``data/processed/star_sgg.h5`` and the fixtures written by
``scripts/legacy/dump_relation_fixtures.py checkpoint`` at
``data/processed/rpcm_<task>_parity_v1.pt``; skipped otherwise.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eosgg.data.star_annotations import read_cache
from eosgg.models.relation.pairs import allowed_class_pairs
from eosgg.models.relation.rpcm import Task
from eosgg.models.sgg import load_rpcm_checkpoint

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
WEIGHTS = os.environ.get("EOSGG_RPCM_WEIGHTS")
STAR = os.environ.get("EOSGG_STAR_ROOT")
FILES = {"predcls": "LOBB_RPCM_PredCls.pth", "sgcls": "LOBB_RPCM_SGCls.pth"}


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
