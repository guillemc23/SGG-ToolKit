r"""Dump legacy scene graph metric (MR@K, mMR@K) reference results for the eosgg tests.

Runs only in the legacy environment (``scripts/legacy/setup_env.sh``). It executes the STAR
toolkit's own ``evaluate_relation_of_one_image`` (``vg_eval.py``) with the ``SGRecall`` and
``SGMeanRecall`` evaluators of ``sgg_eval.py``, exactly as ``do_vg_evaluation`` wires them, on
synthetic ground truth and predictions built to reach every branch of the metric:

- pairs with several ground-truth predicates (STAR is one-to-many), so the recall's
  denominator (unique pairs) differs from the number of relations;
- an image without ground-truth relations and one without predicted pairs (both skipped);
- SGDet detections jittered around the 0.5 IoU threshold, duplicate detections of one object
  and false detections, for oriented (``mmcv.ops.box_iou_rotated``) and horizontal boxes
  (``boxlist_iou``, whose widths are ``x2 - x1 + 1``: the boxes are small so that it matters);
- predicate classes that never occur (they count as a recall of 0 in mMR).

The cut-offs are small (5, 20, 100, 1000) so that every K truncates the synthetic predictions;
the legacy code reads them from its result containers, which this script fills in place of the
hard-coded 1000 / 1500 / 2000.

The legacy package cannot be imported as a whole, so ``maskrcnn_benchmark`` is registered as
bare packages (see ``dump_relation_fixtures.py``); ``maskrcnn_benchmark.layers`` (compiled NMS,
unused here), ``.data`` (dataset statistics, unused) and mmdet's ``bbox_overlaps`` (imported by
both files but never called on this path) are stubbed. Usage::

    .venv-legacy/bin/python scripts/legacy/dump_sgg_eval_fixtures.py metrics
"""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any

import numpy as np
import torch
import typer

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
MB = REPO_ROOT / "legacy" / "maskrcnn_benchmark"
VG = "maskrcnn_benchmark.data.datasets.evaluation.vg"
FIXTURE_VERSION = 1
NUM_REL = 59  # with background, as STAR
KS = (5, 20, 100, 1000)

app = typer.Typer(add_completion=False, rich_markup_mode=None, no_args_is_help=True)


@app.callback()
def main() -> None:
    """Legacy scene graph metric fixtures (a group, so that commands keep their names)."""


def _load(name: str) -> ModuleType:
    """Import a sibling script as a module.

    Args:
        name: Script file stem.

    Returns:
        The module.
    """
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _never(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
    """Stand in for a legacy import that the evaluated path must never call.

    Args:
        *args: Ignored.
        **kwargs: Ignored.

    Raises:
        AssertionError: Always.
    """
    raise AssertionError("stubbed legacy function called")


def _setup_legacy() -> ModuleType:
    """Register the legacy packages and stubs, and import ``vg_eval``.

    Returns:
        The legacy ``vg_eval`` module (its ``sgg_eval`` evaluators are imported with it).
    """
    rel = _load("dump_relation_fixtures")
    for name, path in {
        "maskrcnn_benchmark": MB,
        "maskrcnn_benchmark.structures": MB / "structures",
        "maskrcnn_benchmark.utils": MB / "utils",
        "maskrcnn_benchmark.data.datasets": MB / "data" / "datasets",
        "maskrcnn_benchmark.data.datasets.evaluation": MB / "data" / "datasets" / "evaluation",
        VG: MB / "data" / "datasets" / "evaluation" / "vg",
    }.items():
        rel._package(name, path)
    rel._package("maskrcnn_benchmark.layers", nms=_never)
    rel._package("maskrcnn_benchmark.data", get_dataset_statistics=_never)
    for name in ("mmdet", "mmdet.core", "mmdet.core.bbox"):
        rel._package(name)
    rel._package("mmdet.core.bbox.iou_calculators", bbox_overlaps=_never)
    return importlib.import_module(f"{VG}.vg_eval")


def _evaluate(vg_eval: ModuleType, mode: str, images: list[dict[str, np.ndarray]]) -> dict:
    """Run the legacy recall and mean recall evaluators over images.

    Args:
        vg_eval: The legacy ``vg_eval`` module.
        mode: ``"predcls"``, ``"sgcls"`` or ``"sgdet"``.
        images: Per image: ``gt_boxes``, ``gt_labels``, ``gt_rels``, ``pred_boxes``,
            ``pred_labels``, ``pred_scores``, ``pairs``, ``rel_scores`` (pairs ranked best first).

    Returns:
        ``recall``: ``{K: per evaluated image recall}``; ``mean_recall``: ``{K: mMR}``;
        ``mean_recall_list``: ``{K: per predicate mean recall, predicate 1 first}``.
    """
    from maskrcnn_benchmark.structures.bounding_box import BoxList

    sgg_eval = sys.modules[f"{VG}.sgg_eval"]
    result_dict: dict[str, Any] = {}
    recall = sgg_eval.SGRecall(result_dict)
    recall.register_container(mode)
    mean_recall = sgg_eval.SGMeanRecall(result_dict, NUM_REL, [f"rel{i}" for i in range(NUM_REL)])
    mean_recall.register_container(mode)
    pair_accuracy = sgg_eval.SGPairAccuracy(result_dict)
    pair_accuracy.register_container(mode)
    # The legacy cut-offs are hard-coded container keys; the evaluators iterate over the keys.
    result_dict[f"{mode}_recall"] = {k: [] for k in KS}
    result_dict[f"{mode}_mean_recall"] = dict.fromkeys(KS, 0.0)
    result_dict[f"{mode}_mean_recall_collect"] = {k: [[] for _ in range(NUM_REL)] for k in KS}
    result_dict[f"{mode}_mean_recall_list"] = {k: [] for k in KS}
    evaluator = {
        "eval_recall": recall,
        "eval_mean_recall": mean_recall,
        "eval_pair_accuracy": pair_accuracy,
    }
    global_container = {
        "result_dict": result_dict,
        "mode": mode,
        "multiple_preds": False,
        "num_rel_category": NUM_REL,
        "iou_thres": 0.5,
        "attribute_on": False,
        "num_attributes": 0,
    }
    for image in images:
        box_mode = "xywha" if image["gt_boxes"].shape[1] == 5 else "xyxy"
        gt = BoxList(torch.from_numpy(image["gt_boxes"]), (2000, 2000), box_mode)
        gt.add_field("labels", torch.from_numpy(image["gt_labels"]))
        gt.add_field("relation_tuple", torch.from_numpy(image["gt_rels"]))
        pred = BoxList(torch.from_numpy(image["pred_boxes"]), (2000, 2000), box_mode)
        pred.add_field("pred_labels", torch.from_numpy(image["pred_labels"]))
        pred.add_field("pred_scores", torch.from_numpy(image["pred_scores"]))
        pred.add_field("rel_pair_idxs", torch.from_numpy(image["pairs"]))
        pred.add_field("pred_rel_scores", torch.from_numpy(image["rel_scores"]))
        vg_eval.evaluate_relation_of_one_image(gt, pred, global_container, evaluator)
    mean_recall.calculate_mean_recall(mode)
    return {
        "recall": {k: list(v) for k, v in result_dict[f"{mode}_recall"].items()},
        "mean_recall": dict(result_dict[f"{mode}_mean_recall"]),
        "mean_recall_list": {
            k: list(v) for k, v in result_dict[f"{mode}_mean_recall_list"].items()
        },
    }


def _random_boxes(count: int, box: str, gen: np.random.Generator, small: bool) -> np.ndarray:
    """Draw random boxes.

    Args:
        count: Number of boxes.
        box: ``"obb"`` (le90 ``(cx, cy, w, h, angle)``) or ``"hbb"`` (``(x1, y1, x2, y2)``).
        gen: Random generator.
        small: Sides of 2-12 px (where the legacy ``+1`` widths matter) instead of 10-80 px.

    Returns:
        ``(count, 5)`` or ``(count, 4)`` float32 boxes.
    """
    low, high = (2.0, 12.0) if small else (10.0, 80.0)
    centres = gen.uniform(100.0, 1900.0, size=(count, 2))
    sides = gen.uniform(low, high, size=(count, 2))
    if box == "obb":
        angles = gen.uniform(-np.pi / 2, np.pi / 2, size=(count, 1))
        return np.concatenate((centres, sides, angles), axis=1).astype(np.float32)
    return np.concatenate((centres - sides / 2, centres + sides / 2), axis=1).astype(np.float32)


def _jitter(boxes: np.ndarray, gen: np.random.Generator, scale: float) -> np.ndarray:
    """Shift and resize boxes by a fraction of their size.

    Args:
        boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes.
        gen: Random generator.
        scale: Largest shift, as a fraction of the box side.

    Returns:
        Jittered boxes, same shape and dtype.
    """
    out = boxes.copy()
    if boxes.shape[1] == 5:
        side = boxes[:, 2:4]
        out[:, :2] += gen.uniform(-scale, scale, size=side.shape) * side
        out[:, 2:4] *= 1 + gen.uniform(-scale, scale, size=side.shape)
        out[:, 4] = np.clip(out[:, 4] + gen.uniform(-0.2, 0.2, size=len(out)), -1.5, 1.5)
        return out.astype(np.float32)
    side = np.concatenate((boxes[:, 2:] - boxes[:, :2],) * 2, axis=1)
    out += gen.uniform(-scale, scale, size=out.shape) * side
    x1, x2 = np.minimum(out[:, 0], out[:, 2]), np.maximum(out[:, 0], out[:, 2])
    y1, y2 = np.minimum(out[:, 1], out[:, 3]), np.maximum(out[:, 1], out[:, 3])
    return np.stack((x1, y1, x2, y2), axis=1).astype(np.float32)


def _image(
    mode: str,
    box: str,
    gen: np.random.Generator,
    num_objects: int = 24,
    no_relations: bool = False,
    no_pairs: bool = False,
) -> dict[str, np.ndarray]:
    """Draw one synthetic image: ground truth and a ranked prediction.

    Few object classes (1-4) and predicates (1-6, of 58) make label coincidences, and so
    matches, frequent. Every third relation pair repeats with another predicate.

    Args:
        mode: ``"predcls"``, ``"sgcls"`` or ``"sgdet"``.
        box: ``"obb"`` or ``"hbb"``.
        gen: Random generator.
        num_objects: Ground-truth objects.
        no_relations: Give the image no ground-truth relations.
        no_pairs: Give the prediction no pairs.

    Returns:
        The legacy evaluation inputs of one image (see :func:`_evaluate`).
    """
    gt_boxes = _random_boxes(num_objects, box, gen, small=box == "hbb" and mode == "sgdet")
    gt_labels = gen.integers(1, 5, size=num_objects).astype(np.int64)
    rels: list[tuple[int, int, int]] = []
    if not no_relations:
        for i in range(40):
            s, o = gen.choice(num_objects, size=2, replace=False)
            rels.append((int(s), int(o), int(gen.integers(1, 7))))
            if i % 3 == 0:  # a second predicate on the same pair
                rels.append((int(s), int(o), int(gen.integers(1, 7))))
    gt_rels = np.array(rels, dtype=np.int64).reshape(-1, 3)
    # Ground truth never repeats a whole row (checked on STAR); keep the synthetic data alike.
    if len(gt_rels):
        gt_rels = gt_rels[np.sort(np.unique(gt_rels, axis=0, return_index=True)[1])]

    if mode == "sgdet":
        detected = gen.random(num_objects) < 0.8
        pred_boxes = [_jitter(gt_boxes[detected], gen, 0.25)]
        pred_labels = [np.where(gen.random(detected.sum()) < 0.85, gt_labels[detected], 1)]
        twice = np.flatnonzero(detected)[:4]  # duplicate detections of the same objects
        pred_boxes.append(_jitter(gt_boxes[twice], gen, 0.1))
        pred_labels.append(gt_labels[twice])
        pred_boxes.append(_random_boxes(5, box, gen, small=box == "hbb"))  # false detections
        pred_labels.append(gen.integers(1, 5, size=5))
        boxes, labels = np.concatenate(pred_boxes), np.concatenate(pred_labels).astype(np.int64)
    else:
        boxes = gt_boxes.copy()
        labels = gt_labels.copy()
        if mode == "sgcls":
            wrong = gen.random(num_objects) < 0.2
            labels[wrong] = gen.integers(1, 5, size=int(wrong.sum()))
    scores = gen.uniform(0.3, 1.0, size=len(boxes)).astype(np.float32)
    if mode == "predcls":
        scores[:] = 1.0

    n = len(boxes)
    pairs = np.array([(s, o) for s in range(n) for o in range(n) if s != o], dtype=np.int64)
    if no_pairs:
        pairs = pairs[:0]
    logits = gen.normal(size=(len(pairs), NUM_REL)).astype(np.float32)
    logits[:, 1:7] += 2.0  # predicates that occur in the ground truth win most often
    if mode != "sgdet" and len(pairs):
        # Rank most true relations high (with the right predicate), so every K matters.
        lookup = {(int(s), int(o)): i for i, (s, o) in enumerate(pairs.tolist())}
        for s, o, p in gt_rels.tolist():
            if gen.random() < 0.6:
                logits[lookup[(s, o)], p] += 6.0
    elif len(pairs):
        logits[gen.random(len(pairs)) < 0.3, 1:7] += 4.0
    rel_scores = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    triple = rel_scores[:, 1:].max(1) * scores[pairs[:, 0]] * scores[pairs[:, 1]]
    order = np.argsort(-triple, kind="stable")
    return {
        "gt_boxes": gt_boxes,
        "gt_labels": gt_labels,
        "gt_rels": gt_rels,
        "pred_boxes": boxes.astype(np.float32),
        "pred_labels": labels,
        "pred_scores": scores,
        "pairs": pairs[order],
        "rel_scores": rel_scores[order].astype(np.float32),
    }


def _stored(image: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """Keep what the eosgg metric reads from one synthetic image.

    The predicate scores are reduced to each pair's best predicate (the only thing the legacy
    graph-constrained recall reads from them), which keeps the fixture small.

    Args:
        image: Legacy evaluation inputs of one image (see :func:`_evaluate`).

    Returns:
        The image's tensors, with ``predicates`` (``(R,)`` int64, from 1) in place of
        ``rel_scores``.
    """
    stored = {k: torch.from_numpy(v) for k, v in image.items() if k != "rel_scores"}
    stored["predicates"] = torch.from_numpy(1 + image["rel_scores"][:, 1:].argmax(1))
    return stored


@app.command()
def metrics(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = REPO_ROOT
    / "tests"
    / "fixtures"
    / f"sgg_eval_parity_v{FIXTURE_VERSION}.pt",
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Evaluate synthetic scene graphs with the legacy metric code and save the results.

    Args:
        output: Fixture file to write.
        seed: Random seed.
    """
    vg_eval = _setup_legacy()
    gen = np.random.default_rng(seed)
    cases = []
    for box in ("obb", "hbb"):
        for mode in ("predcls", "sgcls", "sgdet"):
            images = [_image(mode, box, gen) for _ in range(5)]
            images.insert(1, _image(mode, box, gen, no_relations=True))
            images.insert(3, _image(mode, box, gen, no_pairs=True))
            result = _evaluate(vg_eval, mode, images)
            cases.append(
                {
                    "mode": mode,
                    "box": box,
                    "images": [_stored(im) for im in images],
                    **result,
                }
            )
            recall = {k: round(float(np.mean(v)), 4) for k, v in result["recall"].items()}
            typer.echo(f"{box} {mode}: R {recall}, mR {result['mean_recall']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"version": FIXTURE_VERSION, "ks": KS, "num_predicates": NUM_REL - 1, "cases": cases},
        output,
    )
    typer.echo(f"wrote {output}")


if __name__ == "__main__":
    app()
