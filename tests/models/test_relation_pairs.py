"""Tests for candidate pairs, the semantic filter and PPG, against the legacy relation head."""

import numpy as np
import pytest
import torch
from tests.models import relation_fixture as fx

from eosgg.data.star_annotations import StarImage
from eosgg.models.relation.pairs import (
    PairProposalGenerator,
    SemanticPairFilter,
    allowed_class_pairs,
    candidate_pairs,
    ppg_features,
)


def _ppg(mode: str) -> PairProposalGenerator:
    ppg = PairProposalGenerator(max_pairs=fx.load()["meta/max_pairs"])
    ppg.load_state_dict(fx.ppg_state(mode))
    return ppg.eval()


@fx.needs_fixture
@pytest.mark.parametrize("mode", fx.MODES)
def test_pairs_match_legacy(mode: str) -> None:
    pairs = candidate_pairs(len(fx.boxes()))
    assert torch.equal(pairs, fx.record(mode, "pairs_all"))
    kept = SemanticPairFilter(fx.load()["sf_allowed"])(pairs, fx.labels())
    assert torch.equal(kept, fx.record(mode, "pairs_sema"))
    features = ppg_features(fx.boxes(), fx.labels(), kept, num_classes=48)
    torch.testing.assert_close(features, fx.record(mode, "ppg_features"), atol=1e-6, rtol=1e-6)
    # Same pairs in the same (best first) order.
    assert torch.equal(_ppg(mode)(fx.boxes(), fx.labels(), kept), fx.record(mode, "pairs_ppg"))


def test_candidate_pairs_small() -> None:
    assert torch.equal(
        candidate_pairs(3), torch.tensor([[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]])
    )
    assert candidate_pairs(1).shape == (0, 2)
    assert candidate_pairs(0).shape == (0, 2)


def _image(split: str, labels: list[int], relations: list[list[int]]) -> StarImage:
    return StarImage(
        image_id=0,
        width=10,
        height=10,
        split=split,  # type: ignore[arg-type]
        file_name="",
        polygons=np.zeros((len(labels), 8)),
        labels=np.asarray(labels, dtype=np.int64),
        relations=np.asarray(relations, dtype=np.int64).reshape(-1, 3),
    )


def test_allowed_class_pairs_counts_one_split() -> None:
    images = [
        _image("train", [1, 2, 3], [[0, 1, 1], [2, 0, 4]]),
        _image("val", [2, 3], [[0, 1, 1]]),
        _image("train", [3], []),
    ]
    allowed = allowed_class_pairs(images, num_classes=3)
    expected = torch.zeros(4, 4, dtype=torch.bool)
    expected[1, 2] = expected[3, 1] = True
    assert torch.equal(allowed, expected)
    assert allowed_class_pairs(images, num_classes=3, split=None)[2, 3]


def test_semantic_filter_keeps_order_and_rejects_bad_matrix() -> None:
    allowed = torch.zeros(3, 3, dtype=torch.bool)
    allowed[1, 2] = True
    pairs = torch.tensor([[0, 1], [1, 0], [2, 1], [0, 2]])
    labels = torch.tensor([1, 2, 2])
    assert torch.equal(SemanticPairFilter(allowed)(pairs, labels), torch.tensor([[0, 1], [0, 2]]))
    with pytest.raises(ValueError, match="square"):
        SemanticPairFilter(torch.ones(3, 4, dtype=torch.bool))


def test_ppg_keeps_pairs_under_budget_and_chunks() -> None:
    torch.manual_seed(0)
    boxes = torch.cat((torch.rand(12, 2) * 200, torch.rand(12, 2) * 20 + 5, torch.zeros(12, 1)), 1)
    boxes[:, 2:4] = boxes[:, 2:4].sort(dim=1, descending=True).values
    labels = torch.randint(1, 49, (12,))
    pairs = candidate_pairs(12)
    small = PairProposalGenerator(max_pairs=1000).eval()
    assert torch.equal(small(boxes, labels, pairs), pairs)
    whole = PairProposalGenerator(max_pairs=50).eval()
    chunked = PairProposalGenerator(max_pairs=50, chunk_pairs=7).eval()
    chunked.load_state_dict(whole.state_dict())
    kept = whole(boxes, labels, pairs)
    assert kept.shape == (50, 2)
    assert torch.equal(chunked(boxes, labels, pairs), kept)


def test_semantic_filter_copies_the_allowed_matrix() -> None:
    allowed = torch.ones(3, 3, dtype=torch.bool)
    SemanticPairFilter(allowed).allowed.zero_()
    assert bool(allowed.all())
