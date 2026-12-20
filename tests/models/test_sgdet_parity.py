"""SGDet parity with the legacy toolkit (``tests/fixtures/sgdet_parity_v1.pt``).

The fixture runs the genuine legacy ``RotatedTwoStageDetector_Mul.batch`` (detection
selection), ``obj_prediction_nms`` and ``RPCM.nms_per_cls`` (class NMS), and a tiny random
``ROIRelationHead`` in SGDet mode; see ``scripts/legacy/dump_relation_fixtures.py``.
"""

from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch

from eosgg.models.convert import convert_relation_head, convert_roi_head
from eosgg.models.detectors.roi_head import Detections, OrientedRoIHead
from eosgg.models.relation.head import RelationHead, RelationHeadConfig
from eosgg.models.relation.objects import greedy_class_nms, select_detections
from eosgg.models.relation.rpcm import RPCMConfig

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sgdet_parity_v1.pt"
pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="SGDet fixture not present")


@cache
def _load() -> dict[str, Any]:
    data: dict[str, Any] = torch.load(FIXTURE, weights_only=False)
    return data


def _detections(prefix: str, names: tuple[str, str, str, str]) -> Detections:
    """Fixture detections as HOD-Net returns them: sorted by decreasing score."""
    data = _load()
    boxes, scores, labels, logits = (data[f"{prefix}/{n}"] for n in names)
    order = scores.argsort(descending=True, stable=True)
    return Detections(
        boxes[order], scores[order], labels[order], logits[order], torch.arange(len(order))
    )


def _scale(boxes: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    w, h, side = factors.tolist()
    return boxes * torch.tensor([w, h, side, side, 1.0], dtype=torch.float32)


@pytest.mark.parametrize("index", range(5))
def test_selection_matches_legacy(index: int) -> None:
    key = f"select/{index}"
    data = _load()
    det = select_detections(_detections(key, ("in_boxes", "in_scores", "in_labels", "in_logits")))
    assert torch.equal(det.boxes, data[f"{key}/boxes"])
    assert torch.equal(det.class_logits, data[f"{key}/predict_logits"])
    assert torch.equal(det.class_logits[:, 1:].argmax(1) + 1, data[f"{key}/pred_labels"])
    torch.testing.assert_close(_scale(det.boxes, data[f"{key}/factors"]), data[f"{key}/bbox"])


@pytest.mark.parametrize("index", range(3))
def test_class_nms_matches_legacy(index: int) -> None:
    data = _load()
    boxes, logits = data[f"nms/{index}/boxes"], data[f"nms/{index}/logits"]
    decoder = greedy_class_nms(logits, boxes, 0.5, background=-1.0, overwrite=True)
    post = greedy_class_nms(logits, boxes, 0.5, background=0.0, overwrite=False)
    assert torch.equal(decoder, data[f"nms/{index}/decoder"])
    assert torch.equal(post, data[f"nms/{index}/post"])


def test_sgdet_head_matches_legacy() -> None:
    data = _load()
    pool, hidden, embed, mlp, word = data["head/tiny"].tolist()
    rpcm = RPCMConfig(
        feature_dim=pool, hidden_dim=hidden, embed_dim=embed, word_dim=word, mlp_dim=mlp
    )
    config = RelationHeadConfig(rpcm=rpcm, roi_channels=16).for_task("sgdet")
    state = {k: v.float() if v.is_floating_point() else v for k, v in data["head/state"].items()}
    allowed = torch.ones(49, 49, dtype=torch.bool)
    head = RelationHead(config, allowed)
    head.load_state_dict(convert_relation_head(state, allowed))
    head.eval()
    roi_head = OrientedRoIHead(in_channels=16, num_classes=48, fc_channels=32, finest_scale=16)
    roi_head.load_state_dict(
        convert_roi_head({k: v.float() for k, v in data["head/roi_head"].items()})
    )
    roi_head.eval()
    features = [f.float() for f in data["head/features"]]
    width, height = data["head/image_size"].tolist()

    det = select_detections(
        _detections("head", ("det_boxes", "det_scores", "det_labels", "det_logits"))
    )
    boxes = _scale(det.boxes, data["head/factors"])
    torch.testing.assert_close(boxes, data["head/bbox"])
    seen: dict[str, torch.Tensor] = {}
    head.predictor.register_forward_pre_hook(lambda m, a: seen.update(pairs=a[4]))
    graph = head(
        features,
        roi_head,
        data["head/bbox"],
        (width, height),
        logits=det.class_logits,
        nms_boxes=det.boxes,
    )
    assert torch.equal(seen["pairs"], data["head/pairs_final"])  # every pair, unpruned
    assert torch.equal(graph.labels, data["head/result/pred_labels"])
    torch.testing.assert_close(graph.scores, data["head/result/pred_scores"])
    assert torch.equal(graph.pairs, data["head/result/rel_pair_idxs"])
    assert torch.equal(graph.predicates, data["head/result/pred_rel_labels"])
    torch.testing.assert_close(
        graph.predicate_scores, data["head/result/pred_rel_scores"], atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(_scale(det.boxes, data["head/factors"]), data["head/result/boxes"])


def test_sgdet_refined_classes_match_legacy() -> None:
    """The classes RPCM embeds come from the decoder NMS over its refined logits."""
    data = _load()
    refined_logits = data["head/refine_logits"]
    det = select_detections(
        _detections("head", ("det_boxes", "det_scores", "det_labels", "det_logits"))
    )
    labels = greedy_class_nms(refined_logits, det.boxes, 0.5, background=-1.0, overwrite=True)
    assert torch.equal(labels, data["head/refine_labels"])
