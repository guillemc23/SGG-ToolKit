"""Compare the scene graph metrics with the legacy toolkit's ``sgg_eval.py``.

The fixture is written by ``scripts/legacy/dump_sgg_eval_fixtures.py metrics`` in the legacy
environment: synthetic PredCls, SGCls and SGDet scene graphs (oriented and horizontal boxes)
evaluated by the real ``evaluate_relation_of_one_image`` with ``SGRecall`` and
``SGMeanRecall``.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from eosgg.evaluation.sgg import SceneGraphEvaluator

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sgg_eval_parity_v1.pt"


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    loaded: dict[str, Any] = torch.load(FIXTURE, weights_only=False)
    return loaded


def _evaluate(
    reference: dict[str, Any], case: dict[str, Any], offset: float
) -> SceneGraphEvaluator:
    evaluator = SceneGraphEvaluator(
        reference["num_predicates"], ks=reference["ks"], pixel_offset=offset
    )
    for image in case["images"]:
        evaluator.update(
            image["pred_boxes"],
            image["pred_labels"],
            image["pairs"],
            image["predicates"],
            image["gt_boxes"],
            image["gt_labels"],
            image["gt_rels"],
        )
    return evaluator


@pytest.mark.parametrize("box", ["obb", "hbb"])
@pytest.mark.parametrize("mode", ["predcls", "sgcls", "sgdet"])
def test_metrics_match_legacy(reference: dict[str, Any], box: str, mode: str) -> None:
    case = next(c for c in reference["cases"] if c["box"] == box and c["mode"] == mode)
    evaluator = _evaluate(reference, case, offset=1.0 if box == "hbb" else 0.0)
    metrics = evaluator.compute()

    assert metrics.num_images == len(case["recall"][reference["ks"][0]])
    assert metrics.num_skipped == 2
    for k in reference["ks"]:
        ours = [im.recall(k) for im in evaluator.images]
        assert ours == case["recall"][k], (box, mode, k)
        assert metrics.recall[k] == pytest.approx(float(np.mean(case["recall"][k])), abs=1e-12)
        assert metrics.predicate_recall[k] == pytest.approx(case["mean_recall_list"][k], abs=1e-12)
        assert metrics.mean_recall[k] == pytest.approx(case["mean_recall"][k], abs=1e-12)


def test_fixture_exercises_every_cut_off(reference: dict[str, Any]) -> None:
    """Each K sees a different recall somewhere, so truncation is really tested."""
    ks = reference["ks"]
    for case in reference["cases"]:
        if case["mode"] == "sgdet":
            continue
        means = [float(np.mean(case["recall"][k])) for k in ks]
        assert means == sorted(means)
        assert len(set(means)) == len(ks), (case["box"], case["mode"])
