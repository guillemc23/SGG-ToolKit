"""Horizontal-box relation head parity with the legacy toolkit.

The fixture (``tests/fixtures/hbb_relation_parity_v1.pt``) is written by
``scripts/legacy/dump_hbb_relation_fixtures.py components``: the legacy ``ROIRelationHead`` with
``Type Large_RS_HBB`` (semantic filter, ``PPG_HBB``, RPCM), tiny widths and random weights, on
16 random horizontal boxes (one of zero width, one a single point) in PredCls and SGCls mode,
over a tiny lib_mmdet ``StandardRoIHead``.
"""

from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from eosgg.models.convert import convert_relation_head, convert_roi_head, strip_prefix
from eosgg.models.detectors.roi_head import StandardRoIHead
from eosgg.models.relation.geometry import (
    box_info,
    hbb_info,
    layout_masks,
    pair_info,
    position_info,
    union_boxes,
)
from eosgg.models.relation.head import RelationHead, RelationHeadConfig
from eosgg.models.relation.pairs import SemanticPairFilter, candidate_pairs, ppg_features
from eosgg.models.relation.rpcm import RPCMConfig

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "hbb_relation_parity_v1.pt"
MODES = ("predcls", "sgcls")
needs_fixture = pytest.mark.skipif(not FIXTURE.exists(), reason="HBB relation fixture missing")


@cache
def _load() -> dict[str, Any]:
    data: dict[str, Any] = torch.load(FIXTURE, weights_only=False)
    return data


def _record(mode: str, key: str) -> Any:  # noqa: ANN401 (tensors or state dicts)
    data = _load()
    if f"{mode}/{key}/shape" in data:
        return unpack(data[f"{mode}/{key}"], data[f"{mode}/{key}/shape"])
    if key == "ppg_features" and f"{mode}/{key}" not in data:
        return data[f"predcls/{key}"]  # stored once: SGCls prunes on the same classes
    return data[f"{mode}/{key}"]


def unpack(bits: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Bit-packed binary masks back to a float tensor."""
    count = int(torch.tensor(shape.tolist()).prod())
    flat = np.unpackbits(bits.numpy(), count=count).astype(np.float32)
    return torch.from_numpy(flat).reshape(shape.tolist())


def _boxes() -> torch.Tensor:
    value: torch.Tensor = _load()["boxes"]
    return value


def _labels() -> torch.Tensor:
    value: torch.Tensor = _load()["labels"]
    return value


def _size() -> tuple[int, int]:
    width, height = _load()["meta/image_size"].tolist()
    return int(width), int(height)


def _features() -> list[torch.Tensor]:
    return [f.float() for f in _load()["features"]]


def _state(mode: str) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = _record(mode, "state")
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}


def _roi_head() -> StandardRoIHead:
    head = StandardRoIHead(in_channels=16, num_classes=48, fc_channels=32, finest_scale=16)
    head.load_state_dict(convert_roi_head({k: v.float() for k, v in _load()["roi_head"].items()}))
    return head.eval()


def _config(mode: str) -> RelationHeadConfig:
    pool, hidden, embed, mlp, word = _load()["meta/tiny"].tolist()
    rpcm = RPCMConfig(
        feature_dim=pool, hidden_dim=hidden, embed_dim=embed, word_dim=word, mlp_dim=mlp
    )
    config = RelationHeadConfig(rpcm=rpcm, roi_channels=16, box_type="hbb")
    config = config.for_task(mode)  # type: ignore[arg-type]
    return RelationHeadConfig(**{**vars(config), "max_pairs": int(_load()["meta/max_pairs"])})


def _head(mode: str) -> RelationHead:
    allowed = _load()["sf_allowed"]
    head = RelationHead(_config(mode), allowed)
    head.load_state_dict(convert_relation_head(_state(mode), allowed, "hbb"))
    return head.eval()


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual - expected).abs().max() / expected.abs().max().clamp(min=1e-12))


@needs_fixture
@pytest.mark.parametrize("mode", MODES)
def test_published_steps_and_filters(mode: str) -> None:
    config = _config(mode)
    assert config.rpcm.gcn_steps == int(_record(mode, "steps")) == 4
    assert config.semantic_filter


@needs_fixture
@pytest.mark.parametrize("mode", MODES)
def test_pairs_match_legacy(mode: str) -> None:
    boxes, labels = _boxes(), _labels()
    pairs = candidate_pairs(len(boxes))
    assert torch.equal(pairs, _record(mode, "pairs_all"))
    kept = SemanticPairFilter(_load()["sf_allowed"])(pairs, labels)
    assert torch.equal(kept, _record(mode, "pairs_sema"))
    features = ppg_features(boxes, labels, kept, num_classes=48)
    # The zero-width box and the point exercise the legacy zero-denominator guards.
    torch.testing.assert_close(features, _record(mode, "ppg_features"), atol=1e-6, rtol=1e-6)
    head = _head(mode)
    assert torch.equal(head.ppg(boxes, labels, kept), _record(mode, "pairs_ppg"))
    assert torch.equal(head.select_pairs(boxes, labels), _record(mode, "pairs_final"))


@needs_fixture
@pytest.mark.parametrize("mode", MODES)
def test_union_boxes_and_layout_masks_match_legacy(mode: str) -> None:
    boxes, pairs = _boxes(), _record(mode, "pairs_final")
    head, tail = boxes[pairs[:, 0]], boxes[pairs[:, 1]]
    assert torch.equal(union_boxes(head, tail), _record(mode, "union_boxes"))
    masks = layout_masks(head, tail, _size())
    assert torch.equal(masks[:, 0], _record(mode, "rect_head"))
    assert torch.equal(masks[:, 1], _record(mode, "rect_tail"))


@needs_fixture
@pytest.mark.parametrize("mode", MODES)
def test_head_intermediates_match_legacy(mode: str) -> None:
    head = _head(mode)
    seen: dict[str, torch.Tensor] = {}
    predictor = head.predictor
    head.predictor.register_forward_pre_hook(
        lambda m, a: seen.update(roi=a[0], union=a[1], pairs=a[4])
    )
    predictor.pairwise_feature_extractor.register_forward_hook(
        lambda m, a, out: seen.update(objects=out[0], relations=out[1])
    )
    predictor.post_emb.register_forward_pre_hook(lambda m, a: seen.update(objects_gcn=a[0]))
    predictor.down_samp.register_forward_pre_hook(lambda m, a: seen.update(relations_gcn=a[0]))
    labels = _labels()
    graph = head(_features(), _roi_head(), _boxes(), _size(), labels, labels)
    assert torch.equal(seen["pairs"], _record(mode, "pairs_final"))
    torch.testing.assert_close(seen["roi"], _record(mode, "roi_features"), atol=1e-5, rtol=1e-5)
    assert _relative(seen["union"], _record(mode, "union_features")) < 1e-4
    assert _relative(seen["objects"], _record(mode, "obj_feats_in")) < 1e-5
    assert _relative(seen["relations"], _record(mode, "rel_feats_in")) < 1e-4
    assert _relative(seen["objects_gcn"], _record(mode, "obj_feats_gcn")) < 1e-4
    assert _relative(seen["relations_gcn"], _record(mode, "rel_feats_gcn")) < 1e-4
    if mode == "sgcls":
        torch.testing.assert_close(
            graph.object_logits, _record(mode, "refine_logits"), atol=1e-5, rtol=1e-5
        )
    assert torch.equal(graph.pairs, _record(mode, "result/rel_pair_idxs"))
    assert torch.equal(graph.predicates, _record(mode, "result/pred_rel_labels"))
    torch.testing.assert_close(
        graph.predicate_scores, _record(mode, "result/pred_rel_scores"), atol=1e-6, rtol=1e-5
    )
    assert torch.equal(graph.labels, _record(mode, "result/pred_labels"))
    torch.testing.assert_close(graph.scores, _record(mode, "result/pred_scores"))


@needs_fixture
def test_sgcls_logits_come_from_the_horizontal_box_head() -> None:
    roi_head = _roi_head()
    rois = torch.cat((torch.zeros(16, 1), _boxes()), dim=1)
    logits, _ = roi_head(_features(), rois)
    torch.testing.assert_close(logits, _record("sgcls", "det_logits"), atol=1e-5, rtol=1e-5)


@needs_fixture
def test_converter_reads_the_hbb_ppg() -> None:
    allowed = _load()["sf_allowed"]
    state = _state("predcls")
    converted = convert_relation_head(state, allowed, "hbb")
    expected = strip_prefix(state, "PPG_HBB.")
    assert {k[len("ppg.") :] for k in converted if k.startswith("ppg.")} == set(expected)
    stored = {k.replace("PPG_HBB.", "CF_HBB.", 1): v for k, v in state.items()}
    assert set(convert_relation_head(stored, allowed, "hbb")) == set(converted)
    with pytest.raises(KeyError, match="obb PPG"):
        convert_relation_head(state, allowed, "obb")  # the fixture has no oriented PPG


def test_hbb_info_values() -> None:
    boxes = torch.tensor([[10.0, 20.0, 29.0, 59.0]])
    info = hbb_info(boxes, (100, 200))
    expected = torch.tensor([[0.2, 0.2, 0.2, 0.2, 0.1, 0.1, 0.29, 0.295, 20 * 40 / (100 * 200)]])
    torch.testing.assert_close(info, expected)
    torch.testing.assert_close(position_info(boxes, (100, 200)), info)


def test_box_info_hbb_keeps_the_plus_one() -> None:
    boxes = torch.tensor([[0.0, 0.0, 9.0, 19.0]])
    expected = torch.tensor([[0.0, 0.0, 9.0, 19.0, 5.0, 10.0, 10.0, 20.0]]) / 100
    torch.testing.assert_close(box_info(boxes, (50, 40)), expected)
    assert pair_info(box_info(boxes, (50, 40)), box_info(boxes, (50, 40))).shape == (1, 32)


def test_geometry_rejects_other_box_widths() -> None:
    with pytest.raises(ValueError, match="4"):
        union_boxes(torch.zeros(2, 6), torch.zeros(2, 6))


def test_rect_masks_cover_floor_to_ceil() -> None:
    head = torch.tensor([[2.0, 3.0, 10.0, 6.0]])
    tail = torch.tensor([[0.5, 0.5, 2.5, 26.0]])
    masks = layout_masks(head, tail, (27, 27))
    expected_head = torch.zeros(27, 27)
    expected_head[3:7, 2:11] = 1
    expected_tail = torch.zeros(27, 27)
    expected_tail[0:27, 0:4] = 1
    assert torch.equal(masks[0, 0], expected_head)
    assert torch.equal(masks[0, 1], expected_tail)


def test_for_task_horizontal_defaults() -> None:
    base = RelationHeadConfig(box_type="hbb")
    sgdet = base.for_task("sgdet")
    assert (sgdet.rpcm.gcn_steps, sgdet.semantic_filter, sgdet.max_pairs) == (3, False, 10_000)
    assert base.for_task("sgcls").rpcm.gcn_steps == 4
    oriented = RelationHeadConfig().for_task("sgdet")
    assert (oriented.rpcm.gcn_steps, oriented.semantic_filter, oriented.max_pairs) == (
        3,
        False,
        None,
    )


@needs_fixture
def test_predicate_probabilities_sum_to_one() -> None:
    head = _head("predcls")
    graph = head(_features(), _roi_head(), _boxes(), _size(), _labels())
    torch.testing.assert_close(graph.predicate_scores.sum(1), torch.ones(len(graph.pairs)))
    assert F.softmax(graph.object_logits, dim=-1).shape == (16, 49)
