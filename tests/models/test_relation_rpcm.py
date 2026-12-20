"""Tests for the RPCM predictor, against the legacy relation head's intermediate results."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from tests.models import relation_fixture as fx

from eosgg.models.convert import RPCM_UNUSED, convert_rpcm_predictor
from eosgg.models.relation.rpcm import RPCMConfig, RPCMPredictor, onehot_logits


def _predictor(mode: str) -> RPCMPredictor:
    model = RPCMPredictor(fx.rpcm_config(mode))
    model.load_state_dict(convert_rpcm_predictor(fx.predictor_state(mode)))
    return model.eval()


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual - expected).abs().max() / expected.abs().max())


@fx.needs_fixture
@pytest.mark.parametrize("mode", fx.MODES)
def test_predictor_matches_legacy(mode: str) -> None:
    model = _predictor(mode)
    seen: dict[str, torch.Tensor] = {}
    model.pairwise_feature_extractor.register_forward_hook(
        lambda m, a, out: seen.update(objects=out[0], relations=out[1])
    )
    model.post_emb.register_forward_pre_hook(lambda m, a: seen.update(objects_gcn=a[0]))
    model.down_samp.register_forward_pre_hook(lambda m, a: seen.update(relations_gcn=a[0]))
    pairs = fx.record(mode, "pairs_final")
    inputs = (
        {"labels": fx.labels()} if mode == "predcls" else {"logits": fx.record(mode, "det_logits")}
    )
    with torch.no_grad():
        object_logits, predicate_logits = model(
            fx.record(mode, "roi_features"),
            fx.record(mode, "union_features"),
            fx.boxes(),
            fx.image_size(),
            pairs,
            **inputs,
        )
    assert _relative(seen["objects"], fx.record(mode, "obj_feats_in")) < 1e-6
    assert _relative(seen["relations"], fx.record(mode, "rel_feats_in")) < 1e-6
    assert _relative(seen["objects_gcn"], fx.record(mode, "obj_feats_gcn")) < 1e-5
    assert _relative(seen["relations_gcn"], fx.record(mode, "rel_feats_gcn")) < 1e-5
    assert _relative(object_logits, fx.record(mode, "refine_logits")) < 1e-5
    # The legacy result is sorted by triple score: match its rows to ours by pair.
    position = {tuple(p): i for i, p in enumerate(pairs.tolist())}
    rows = torch.tensor(
        [position[tuple(p)] for p in fx.record(mode, "result/rel_pair_idxs").tolist()]
    )
    probs = F.softmax(predicate_logits, dim=-1)[rows]
    torch.testing.assert_close(
        probs, fx.record(mode, "result/pred_rel_scores"), atol=1e-6, rtol=1e-5
    )


@fx.needs_fixture
def test_converter_drops_unused_modules() -> None:
    state = fx.predictor_state("predcls")
    assert any(k.startswith(RPCM_UNUSED) for k in state)
    converted = convert_rpcm_predictor(state)
    assert not any(k.startswith(RPCM_UNUSED) for k in converted)
    assert set(converted) == set(RPCMPredictor(fx.rpcm_config("predcls")).state_dict())


def _tiny() -> RPCMConfig:
    return RPCMConfig(feature_dim=16, hidden_dim=8, embed_dim=6, word_dim=5, mlp_dim=8, gcn_steps=2)


def test_config_checks_widths() -> None:
    with pytest.raises(ValueError, match="twice"):
        RPCMConfig(feature_dim=100, mlp_dim=40)


def test_graph_matches_dense_adjacency() -> None:
    torch.manual_seed(0)
    model = RPCMPredictor(_tiny()).eval()
    graph = model.gcn_collect_feat
    objects, num = torch.randn(6, 16), 6
    pairs = torch.tensor([[0, 1], [1, 0], [2, 3], [0, 4], [5, 0], [3, 1], [4, 5]])
    relations = torch.randn(len(pairs), 16)
    new_objects, new_relations = graph(objects, relations, pairs)

    # The legacy dense formulation (RPCM._get_map_idxs and _Collection_Unit).
    eps = 1e-7
    subj = torch.zeros(num, len(pairs)).index_put_(
        (pairs[:, 0], torch.arange(len(pairs))), torch.tensor(1.0)
    )
    obj = torch.zeros(num, len(pairs)).index_put_(
        (pairs[:, 1], torch.arange(len(pairs))), torch.tensor(1.0)
    )
    oo = 1 - torch.eye(num)
    s, o = pairs[:, 0], pairs[:, 1]
    rr = (
        (s[:, None] == s[None])
        | (o[:, None] == o[None])
        | (s[:, None] == o[None])
        | (o[:, None] == s[None])
    ).float()
    rr.fill_diagonal_(0)

    def collect(unit: int, source: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        message: torch.Tensor = graph.collect_units[unit](source)  # relu(fc(source))
        return adj @ message / (adj.sum(1, keepdim=True) + eps)

    dense_objects = (
        objects
        + (collect(4, objects, oo) + collect(0, relations, subj) + collect(1, relations, obj)) / 3
    )
    dense_relations = (
        relations
        + (collect(2, objects, subj.t()) + collect(3, objects, obj.t()) + collect(5, relations, rr))
        / 3
    )
    torch.testing.assert_close(new_objects, dense_objects)
    torch.testing.assert_close(new_relations, dense_relations)


def test_predcls_keeps_labels_and_sgcls_refines() -> None:
    torch.manual_seed(1)
    model = RPCMPredictor(_tiny()).eval()
    boxes = torch.tensor([[10.0, 10, 8, 4, 0.1], [30, 12, 6, 6, 0.0], [20, 30, 12, 3, -0.4]])
    pairs = torch.tensor([[0, 1], [1, 2], [2, 0]])
    roi, union = torch.randn(3, 16), torch.randn(3, 16)
    labels = torch.tensor([3, 7, 48])
    with torch.no_grad():
        object_logits, predicate_logits = model(roi, union, boxes, (40, 40), pairs, labels=labels)
        assert torch.equal(object_logits, onehot_logits(labels, 49))
        assert predicate_logits.shape == (3, 59)
        refined, _ = model(roi, union, boxes, (40, 40), pairs, logits=torch.randn(3, 49))
        assert refined.shape == (3, 49)
    with pytest.raises(ValueError, match="required"):
        model(roi, union, boxes, (40, 40), pairs)
