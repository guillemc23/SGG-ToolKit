"""End-to-end tests of the relation head against the legacy ROIRelationHead."""

import pytest
import torch
from tests.models import relation_fixture as fx

from eosgg.models.convert import convert_relation_head
from eosgg.models.relation.head import (
    RelationHead,
    RelationHeadConfig,
    SceneGraph,
    build_scene_graph,
)
from eosgg.models.relation.rpcm import RPCMConfig


@fx.needs_fixture
@pytest.mark.parametrize("mode", fx.MODES)
def test_head_matches_legacy(mode: str) -> None:
    head = fx.relation_head(mode)
    seen: dict[str, torch.Tensor] = {}
    head.predictor.register_forward_pre_hook(
        lambda m, a: seen.update(roi=a[0], union=a[1], pairs=a[4])
    )
    # The legacy SGCls filters read the ground-truth classes.
    graph = head(
        fx.features(), fx.roi_head(), fx.boxes(), fx.image_size(), fx.labels(), fx.labels()
    )
    assert torch.equal(seen["pairs"], fx.record(mode, "pairs_final"))
    torch.testing.assert_close(seen["roi"], fx.record(mode, "roi_features"), atol=1e-5, rtol=1e-5)
    union = fx.record(mode, "union_features")
    assert (seen["union"] - union).abs().max() < 1e-4 * union.abs().max()
    assert torch.equal(graph.pairs, fx.record(mode, "result/rel_pair_idxs"))
    assert torch.equal(graph.predicates, fx.record(mode, "result/pred_rel_labels"))
    torch.testing.assert_close(
        graph.predicate_scores, fx.record(mode, "result/pred_rel_scores"), atol=1e-6, rtol=1e-5
    )
    assert torch.equal(graph.labels, fx.record(mode, "result/pred_labels"))
    torch.testing.assert_close(graph.scores, fx.record(mode, "result/pred_scores"))


@fx.needs_fixture
def test_sgcls_filters_default_to_predicted_classes() -> None:
    head = fx.relation_head("sgcls")
    roi_head = fx.roi_head()
    seen: dict[str, torch.Tensor] = {}
    head.semantic_filter.register_forward_hook(lambda m, a, out: seen.update(labels=a[1]))
    head(fx.features(), roi_head, fx.boxes(), fx.image_size(), fx.labels())
    logits, _ = roi_head(fx.features(), torch.cat((torch.zeros(16, 1), fx.boxes()), dim=1))
    assert torch.equal(seen["labels"], logits[:, 1:].argmax(dim=1) + 1)


@fx.needs_fixture
def test_converter_rejects_unknown_keys() -> None:
    state = dict(fx.record("predcls", "state"))
    state["mystery.weight"] = torch.zeros(1)
    with pytest.raises(KeyError, match="mystery"):
        convert_relation_head(state, fx.load()["sf_allowed"])
    no_ppg = {k: v for k, v in fx.record("predcls", "state").items() if not k.startswith("PPG.")}
    with pytest.raises(KeyError, match="PPG"):
        convert_relation_head(no_ppg, fx.load()["sf_allowed"])


@fx.needs_fixture
def test_no_allowed_pair_gives_an_empty_graph() -> None:
    head = fx.relation_head("predcls")
    head.semantic_filter.allowed.zero_()
    graph = head(fx.features(), fx.roi_head(), fx.boxes(), fx.image_size(), fx.labels())
    assert graph.pairs.shape == (0, 2)
    assert graph.predicate_scores.shape == (0, 59)
    assert torch.equal(graph.labels, fx.labels())


def test_predcls_needs_labels() -> None:
    head = RelationHead(RelationHeadConfig(rpcm=RPCMConfig(feature_dim=16, mlp_dim=8)))
    with pytest.raises(ValueError, match="labels"):
        head([], None, torch.zeros(2, 5), (10, 10))


def test_for_task_sets_graph_steps() -> None:
    assert RelationHeadConfig().for_task("sgcls").rpcm.gcn_steps == 3
    assert RelationHeadConfig().for_task("predcls").rpcm.gcn_steps == 4


def test_build_scene_graph_ranks_triples() -> None:
    boxes = torch.zeros(3, 5)
    object_logits = torch.tensor([[0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [0.0, 3.0, 3.0]])
    predicate_logits = torch.tensor([[0.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    pairs = torch.tensor([[0, 2], [0, 1]])
    graph = build_scene_graph(boxes, object_logits, predicate_logits, pairs)
    assert isinstance(graph, SceneGraph)
    assert torch.equal(graph.pairs, torch.tensor([[0, 1], [0, 2]]))  # 0.56 > 0.46
    assert (graph.triple_scores[:-1] >= graph.triple_scores[1:]).all()
    assert torch.equal(graph.labels, torch.tensor([1, 2, 1]))
    expected = graph.predicate_scores[:, 1:].max(dim=1).values
    torch.testing.assert_close(
        graph.triple_scores,
        expected * graph.scores[graph.pairs[:, 0]] * graph.scores[graph.pairs[:, 1]],
    )
    assert graph.to("cpu").pairs.device.type == "cpu"
