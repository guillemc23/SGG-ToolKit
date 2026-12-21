r"""Dump legacy detection mAP reference results for the eosgg tests.

Runs only in the legacy environment (``scripts/legacy/setup_env.sh``). It evaluates synthetic
detections with mmrotate's ``eval_rbbox_map`` (oriented boxes, ``mmcv.ops.box_iou_rotated``)
and mmdet's ``eval_map`` (horizontal boxes, with and without ``use_legacy_coordinate``), with
both AP interpolations (VOC 2007 11 points and area). The detections are built to reach every
branch of the matching: duplicates of a matched object, a detection whose best ground truth is
already taken while its second best is free, detections just under and over the IoU
threshold, images without ground truth of a class, a class without ground truth and a class
without detections. Scores have no ties (the legacy sort is not stable).

Importing ``mmdet`` or ``mmrotate`` as packages pulls in the toolkit's detectors, so their
``core.evaluation`` folders are registered as bare packages and only the metric files run.
Their process pools are replaced by a serial ``starmap``, and ``np.bool`` (removed in numpy
1.24, used by both files) is restored as ``bool``. Usage::

    .venv-legacy/bin/python scripts/legacy/dump_map_fixtures.py detection
"""

import importlib
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Annotated, Any

import numpy as np
import torch
import typer

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
LEGACY = REPO_ROOT / "legacy"
FIXTURE_VERSION = 1
NUM_CLASSES = 6  # class 5 (0-based 4) has no ground truth, class 6 no detection

app = typer.Typer(add_completion=False, rich_markup_mode=None, no_args_is_help=True)


@app.callback()
def main() -> None:
    """Legacy detection mAP fixtures (a group, so that commands keep their names)."""


def _package(name: str, path: Path | None = None) -> ModuleType:
    """Register a bare package whose ``__init__`` never runs.

    Args:
        name: Module name.
        path: Real directory, so that its submodules import from their files.

    Returns:
        The module.
    """
    module = ModuleType(name)
    module.__path__ = [str(path)] if path is not None else []
    sys.modules[name] = module
    return module


class _SerialPool:
    """A ``multiprocessing.Pool`` stand-in that runs ``starmap`` in the calling process."""

    def starmap(self, func: Callable[..., Any], iterable: Iterable[tuple[Any, ...]]) -> list[Any]:
        """Apply ``func`` to each argument tuple.

        Args:
            func: Function.
            iterable: Argument tuples.

        Returns:
            The results, in order.
        """
        return [func(*args) for args in iterable]

    def close(self) -> None:
        """Do nothing (nothing to close)."""


def _setup_legacy() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Import the legacy mAP functions.

    Returns:
        ``(eval_rbbox_map, eval_map)``.
    """
    np.bool = bool  # type: ignore[assignment,misc,attr-defined,unused-ignore]
    mmdet_eval = LEGACY / "mmdetection_RS" / "mmdet" / "core" / "evaluation"
    _package("mmdet", mmdet_eval.parents[1])
    core = _package("mmdet.core", mmdet_eval.parent)
    _package("mmdet.core.evaluation", mmdet_eval)
    mean_ap = importlib.import_module("mmdet.core.evaluation.mean_ap")
    mean_ap.Pool = lambda nproc: _SerialPool()  # type: ignore[attr-defined]
    core.average_precision = mean_ap.average_precision  # type: ignore[attr-defined]
    mmrotate_eval = LEGACY / "mmrote_RS" / "mmrotate" / "core" / "evaluation"
    _package("mmrotate", mmrotate_eval.parents[1])
    _package("mmrotate.core", mmrotate_eval.parent)
    _package("mmrotate.core.evaluation", mmrotate_eval)
    rotated = importlib.import_module("mmrotate.core.evaluation.eval_map")
    rotated.get_context = lambda method: SimpleNamespace(Pool=lambda nproc: _SerialPool())  # type: ignore[attr-defined]
    return rotated.eval_rbbox_map, mean_ap.eval_map


def _boxes(count: int, box: str, gen: np.random.Generator) -> np.ndarray:
    """Draw random boxes well apart from each other.

    Args:
        count: Number of boxes.
        box: ``"obb"`` (le90 ``(cx, cy, w, h, angle)``) or ``"hbb"`` (``(x1, y1, x2, y2)``).
        gen: Random generator.

    Returns:
        ``(count, 5)`` or ``(count, 4)`` float32 boxes.
    """
    centres = gen.uniform(50.0, 950.0, size=(count, 2))
    sides = gen.uniform(6.0, 40.0, size=(count, 2))
    if box == "obb":
        angles = gen.uniform(-np.pi / 2, np.pi / 2, size=(count, 1))
        return np.concatenate((centres, sides, angles), axis=1).astype(np.float32)
    return np.concatenate((centres - sides / 2, centres + sides / 2), axis=1).astype(np.float32)


def _shift(boxes: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """Move boxes along their width by a fraction of it.

    Oriented boxes also grow 1 % wide and shrink 1 % high: MMCV 1.6's ``box_iou_rotated`` is
    wrong for two boxes of exactly the same size and angle (their long edges are collinear),
    which real detections never are.

    Args:
        boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes.
        fraction: ``(N,)`` shift as a fraction of the width.

    Returns:
        The shifted boxes.
    """
    out = boxes.copy()
    if boxes.shape[1] == 5:
        out[:, 0] += fraction * boxes[:, 2] * np.cos(boxes[:, 4])
        out[:, 1] += fraction * boxes[:, 2] * np.sin(boxes[:, 4])
        out[:, 2:4] *= np.array([1.01, 0.99], dtype=np.float32)
    else:
        width = boxes[:, 2] - boxes[:, 0]
        out[:, 0] += fraction * width
        out[:, 2] += fraction * width
    return out


def _image(box: str, gen: np.random.Generator) -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    """Draw one image's ground truth and per-class detections.

    Args:
        box: ``"obb"`` or ``"hbb"``.
        gen: Random generator.

    Returns:
        ``(per-class (k, 6 or 5) detections with the score last, annotation dict)`` in the
        legacy layout (0-based classes).
    """
    gt_labels = gen.choice([0, 1, 2, 3, 5], size=int(gen.integers(3, 12)))
    gt = _boxes(len(gt_labels), box, gen)
    dets: list[list[np.ndarray]] = [[] for _ in range(NUM_CLASSES)]
    for i, label in enumerate(gt_labels):
        if label == 5 or gen.random() < 0.2:
            continue  # class 6 (0-based 5) is never detected; some objects are missed
        # A shift of 0.25 of the width is IoU 0.6 (true positive), 0.40 is IoU 0.43 (false).
        shift = gen.choice([0.05, 0.25, 0.4])
        dets[label].append(_shift(gt[i : i + 1], np.array([shift])))
        if gen.random() < 0.3:  # a duplicate: false positive once the object is taken
            dets[label].append(_shift(gt[i : i + 1], np.array([-0.1])))
    # Two overlapping objects of class 1: the better detection of the first one also overlaps
    # the second one less; the second detection's best match is the (taken) first object.
    pair = _boxes(1, box, gen)
    twins = np.concatenate((pair, _shift(pair, np.array([0.3]))))
    gt = np.concatenate((gt, twins))
    gt_labels = np.concatenate((gt_labels, [0, 0]))
    dets[0].append(_shift(pair, np.array([0.05])))
    dets[0].append(_shift(pair, np.array([0.12])))
    for c in range(NUM_CLASSES - 1):  # false detections, class 5 (0-based 4) only has these
        dets[c].append(_boxes(int(gen.integers(0, 3)), box, gen))
    results = []
    for c in range(NUM_CLASSES):
        boxes = np.concatenate(dets[c]) if dets[c] else np.zeros((0, gt.shape[1]), np.float32)
        scores = gen.uniform(0.05, 1.0, size=(len(boxes), 1)).astype(np.float32)
        results.append(np.concatenate((boxes, scores), axis=1))
    return results, {"bboxes": gt, "labels": gt_labels.astype(np.int64)}


@app.command()
def detection(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = REPO_ROOT
    / "tests"
    / "fixtures"
    / f"map_parity_v{FIXTURE_VERSION}.pt",
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Evaluate synthetic detections with the legacy mAP code and save the results.

    Args:
        output: Fixture file to write.
        seed: Random seed.
    """
    eval_rbbox_map, eval_map = _setup_legacy()
    gen = np.random.default_rng(seed)
    cases = []
    for box in ("obb", "hbb"):
        images = [_image(box, gen) for _ in range(8)]
        results, annotations = [r for r, _ in images], [a for _, a in images]
        settings: list[tuple[str, bool]] = [("11points", False), ("area", False)]
        if box == "hbb":
            settings += [("11points", True)]
        for mode, legacy_coordinate in settings:
            if box == "obb":
                mean_ap, per_class = eval_rbbox_map(
                    results,
                    annotations,
                    iou_thr=0.5,
                    use_07_metric=mode == "11points",
                    logger="silent",
                    nproc=1,
                )
            else:
                mean_ap, per_class = eval_map(
                    results,
                    annotations,
                    iou_thr=0.5,
                    dataset="voc07" if mode == "11points" else None,
                    logger="silent",
                    nproc=1,
                    use_legacy_coordinate=legacy_coordinate,
                )
            cases.append(
                {
                    "box": box,
                    "mode": mode,
                    "pixel_offset": 1.0 if legacy_coordinate else 0.0,
                    "images": [
                        {
                            "boxes": torch.from_numpy(np.concatenate([d[:, :-1] for d in r])),
                            "scores": torch.from_numpy(np.concatenate([d[:, -1] for d in r])),
                            "labels": torch.cat(
                                [torch.full((len(d),), c + 1) for c, d in enumerate(r)]
                            ),
                            "gt_boxes": torch.from_numpy(a["bboxes"]),
                            "gt_labels": torch.from_numpy(a["labels"] + 1),
                        }
                        for r, a in zip(results, annotations, strict=True)
                    ],
                    "mean_ap": float(mean_ap),
                    "ap": [float(c["ap"]) for c in per_class],
                    "num_gts": [int(c["num_gts"]) for c in per_class],
                    "num_dets": [int(c["num_dets"]) for c in per_class],
                }
            )
            aps = [round(float(c["ap"]), 4) for c in per_class]
            typer.echo(f"{box} {mode} offset={legacy_coordinate}: mAP {mean_ap:.4f}, AP {aps}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": FIXTURE_VERSION, "num_classes": NUM_CLASSES, "cases": cases}, output)
    typer.echo(f"wrote {output}")


if __name__ == "__main__":
    app()
