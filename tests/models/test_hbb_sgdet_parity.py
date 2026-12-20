"""Horizontal-box SGDet parity with the legacy toolkit (``tests/fixtures/hbb_sgdet_parity_v1.pt``).

The fixture runs the genuine legacy ``TwoStageDetector_RS_HBB.batch`` (detection selection,
zero-area drop, ground-truth matching), ``obj_prediction_nms`` and ``RPCM.nms_per_cls`` (class
NMS on per-class boxes), and a tiny random ``ROIRelationHead`` in SGDet mode whose PPG reads
the matched labels; see ``scripts/legacy/dump_hbb_relation_fixtures.py``.
"""

from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch

from eosgg.models.convert import convert_relation_head, convert_roi_head
from eosgg.models.detectors.roi_head import Detections, StandardRoIHead
from eosgg.models.relation.head import RelationHead, RelationHeadConfig
from eosgg.models.relation.objects import (
    HBB_SGDET_SCORE_THRESHOLDS,
    class_overlaps,
    greedy_class_nms,
    match_labels,
    select_detections,
)
from eosgg.models.relation.rpcm import RPCMConfig

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "hbb_sgdet_parity_v1.pt"
pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="HBB SGDet fixture not present")


@cache
def _load() -> dict[str, Any]:
    data: dict[str, Any] = torch.load(FIXTURE, weights_only=False)
    return data


def _detections(prefix: str, names: tuple[str, str, str, str, str]) -> Detections:
    """Fixture detections as HOD-Net returns them: sorted by decreasing score."""
    data = _load()
    boxes, scores, labels, logits, per_class = (data[f"{prefix}/{n}"] for n in names)
    order = scores.argsort(descending=True, stable=True)
    return Detections(
        boxes[order],
        scores[order],
        labels[order],
        logits[order],
        torch.arange(len(order)),
        boxes_per_class=per_class[order],
    )


def _scale(boxes: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    w, h = factors.tolist()
    return boxes * torch.tensor([w, h, w, h], dtype=torch.float32)


SELECT = ("in_boxes", "in_scores", "in_labels", "in_logits", "in_per_class")
HEAD = ("det_boxes", "det_scores", "det_labels", "det_logits", "det_per_class")


@pytest.mark.parametrize("index", range(5))
def test_selection_matches_legacy(index: int) -> None:
    key = f"select/{index}"
    data = _load()
    det = select_detections(_detections(key, SELECT), HBB_SGDET_SCORE_THRESHOLDS)
    assert det.boxes_per_class is not None
    assert torch.equal(det.boxes_per_class, data[f"{key}/per_class"])
    assert torch.equal(det.class_logits, data[f"{key}/predict_logits"])
    assert torch.equal(det.class_logits[:, 1:].argmax(1) + 1, data[f"{key}/pred_labels"])
    torch.testing.assert_close(_scale(det.boxes, data[f"{key}/factors"]), data[f"{key}/bbox"])
    matched = match_labels(det.boxes, data[f"{key}/gt_boxes"], data[f"{key}/gt_labels"])
    assert torch.equal(matched, data[f"{key}/labels"])


@pytest.mark.parametrize("index", range(3))
def test_class_nms_matches_legacy(index: int) -> None:
    data = _load()
    per_class, logits = data[f"nms/{index}/per_class"], data[f"nms/{index}/logits"]
    decoder = greedy_class_nms(logits, per_class, 0.5, background=-1.0, overwrite=True)
    post = greedy_class_nms(logits, per_class, 0.5, background=0.0, overwrite=False)
    assert torch.equal(decoder, data[f"nms/{index}/decoder"])
    assert torch.equal(post, data[f"nms/{index}/post"])
    if f"nms/{index}/overlaps" in data:
        assert torch.equal(class_overlaps(per_class), data[f"nms/{index}/overlaps"])


def _head() -> tuple[RelationHead, StandardRoIHead]:
    data = _load()
    pool, hidden, embed, mlp, word = data["head/tiny"].tolist()
    rpcm = RPCMConfig(
        feature_dim=pool, hidden_dim=hidden, embed_dim=embed, word_dim=word, mlp_dim=mlp
    )
    config = RelationHeadConfig(rpcm=rpcm, roi_channels=16, box_type="hbb").for_task("sgdet")
    config = RelationHeadConfig(**{**vars(config), "max_pairs": int(data["head/max_pairs"])})
    state = {k: v.float() if v.is_floating_point() else v for k, v in data["head/state"].items()}
    allowed = torch.ones(49, 49, dtype=torch.bool)
    head = RelationHead(config, allowed)
    head.load_state_dict(convert_relation_head(state, allowed, "hbb"))
    roi_head = StandardRoIHead(in_channels=16, num_classes=48, fc_channels=32, finest_scale=16)
    roi_head.load_state_dict(
        convert_roi_head({k: v.float() for k, v in data["head/roi_head"].items()})
    )
    return head.eval(), roi_head.eval()


def test_sgdet_head_matches_legacy() -> None:
    data = _load()
    head, roi_head = _head()
    features = [f.float() for f in data["head/features"]]
    width, height = data["head/image_size"].tolist()

    det = select_detections(_detections("head", HEAD), HBB_SGDET_SCORE_THRESHOLDS)
    assert det.boxes_per_class is not None
    boxes = _scale(det.boxes, data["head/factors"])
    torch.testing.assert_close(boxes, data["head/bbox"])
    matched = match_labels(det.boxes, data["head/gt_boxes"], data["head/gt_labels"])
    assert torch.equal(matched, data["head/matched_labels"])
    assert int((matched == 0).sum()) > 0  # unmatched detections reach PPG as the last class
    seen: dict[str, torch.Tensor] = {}
    head.predictor.register_forward_pre_hook(lambda m, a: seen.update(pairs=a[4]))
    graph = head(
        features,
        roi_head,
        data["head/bbox"],
        (width, height),
        filter_labels=matched,
        logits=det.class_logits,
        nms_boxes=det.boxes_per_class,
    )
    assert len(data["head/pairs_all"]) > int(data["head/max_pairs"])  # PPG pruned
    assert torch.equal(seen["pairs"], data["head/pairs_final"])
    assert torch.equal(graph.labels, data["head/result/pred_labels"])
    torch.testing.assert_close(graph.scores, data["head/result/pred_scores"])
    assert torch.equal(graph.pairs, data["head/result/rel_pair_idxs"])
    assert torch.equal(graph.predicates, data["head/result/pred_rel_labels"])
    torch.testing.assert_close(
        graph.predicate_scores, data["head/result/pred_rel_scores"], atol=1e-6, rtol=1e-5
    )
    # The legacy result reports each detection's box for its final class, at network scale.
    rows = torch.arange(len(graph.labels))
    reported = _scale(det.boxes_per_class[rows, graph.labels], data["head/factors"])
    torch.testing.assert_close(reported, data["head/result/boxes"])


def test_sgdet_refined_classes_match_legacy() -> None:
    """The classes RPCM embeds come from the decoder NMS over its refined logits."""
    data = _load()
    det = select_detections(_detections("head", HEAD), HBB_SGDET_SCORE_THRESHOLDS)
    assert det.boxes_per_class is not None
    labels = greedy_class_nms(
        data["head/refine_logits"], det.boxes_per_class, 0.5, background=-1.0, overwrite=True
    )
    assert torch.equal(labels, data["head/refine_labels"])


def test_class_nms_rejects_mismatched_boxes() -> None:
    with pytest.raises(ValueError, match="per-class"):
        greedy_class_nms(torch.zeros(3, 49), torch.zeros(3, 4), 0.5, -1.0, True)


def test_match_labels_threshold_and_empty() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 12.0], [52.0, 52.0, 70.0, 70.0]])
    labels = match_labels(boxes, gt, torch.tensor([7, 9]))
    assert labels.tolist() == [7, 0]  # IoU 10/12 and 64/388
    assert match_labels(boxes, gt[:0], torch.zeros(0, dtype=torch.int64)).tolist() == [0, 0]
