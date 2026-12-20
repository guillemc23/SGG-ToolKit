"""Dump MMCV / mmrotate reference outputs for the eosgg parity tests.

This script is the **only** place in the repository allowed to import ``mmcv``. It runs in the
legacy environment created by ``scripts/legacy/setup_env.sh`` (Python 3.10, torch 1.12,
mmcv-full 1.6.0), never in the eosgg environment::

    .venv-legacy/bin/python scripts/legacy/dump_mmcv_fixtures.py

Inputs are generated deterministically and stored next to the outputs, so the eosgg tests
only need the fixture file. The mmrotate box transforms are loaded straight from
``legacy/mmrote_RS/mmrotate/core/bbox/transforms.py`` (self-contained: cv2, numpy, torch).
"""

import ast
import importlib.util
import math
from pathlib import Path
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Annotated, Any

import numpy as np
import torch
import typer

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_VERSION = 1

app = typer.Typer(add_completion=False, rich_markup_mode=None)


def _random_obb(
    gen: torch.Generator, n: int, spread: float, offset: float, min_side: float, max_side: float
) -> torch.Tensor:
    """Sample float32 le90 oriented boxes.

    Args:
        gen: Random generator.
        n: Number of boxes.
        spread: Side of the square region where centres are sampled.
        offset: Offset added to both centre coordinates.
        min_side: Minimum side length.
        max_side: Maximum side length.

    Returns:
        Boxes of shape ``(n, 5)`` as ``(cx, cy, w, h, angle)`` with ``w >= h`` and the angle
        in ``[-pi/2, pi/2)``.
    """
    centre = torch.rand(n, 2, generator=gen) * spread + offset
    sides = torch.rand(n, 2, generator=gen) * (max_side - min_side) + min_side
    w = sides.max(dim=1).values
    h = sides.min(dim=1).values
    angle = (torch.rand(n, generator=gen) - 0.5) * math.pi
    return torch.stack((centre[:, 0], centre[:, 1], w, h, angle), dim=1)


def _load_mmrotate_transforms(path: Path) -> ModuleType:
    """Import mmrotate's ``core/bbox/transforms.py`` without importing the package.

    Args:
        path: Path to ``transforms.py``.

    Returns:
        The loaded module.

    Raises:
        RuntimeError: If the module cannot be loaded.
    """
    spec = importlib.util.spec_from_file_location("mmrotate_transforms", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dump_iou(gen: torch.Generator, out: dict[str, Any]) -> None:
    """Record ``mmcv.ops.box_iou_rotated`` outputs.

    Args:
        gen: Random generator.
        out: Fixture dictionary, updated in place.
    """
    from mmcv.ops import box_iou_rotated

    small1 = _random_obb(gen, 150, 200.0, 0.0, 2.0, 60.0)
    small2 = _random_obb(gen, 120, 200.0, 0.0, 2.0, 60.0)
    large1 = _random_obb(gen, 50, 300.0, 20000.0, 4.0, 120.0)
    large2 = _random_obb(gen, 50, 300.0, 20000.0, 4.0, 120.0)
    boxes1 = torch.cat((small1, large1))
    boxes2 = torch.cat((small2, large2))
    out["iou/boxes1"] = boxes1
    out["iou/boxes2"] = boxes2
    out["iou/pairwise"] = box_iou_rotated(boxes1, boxes2)
    out["iou/pairwise_iof"] = box_iou_rotated(boxes1, boxes2, mode="iof")
    count = min(len(boxes1), len(boxes2))
    out["iou/aligned"] = box_iou_rotated(boxes1[:count], boxes2[:count], aligned=True)


def _dump_nms(gen: torch.Generator, out: dict[str, Any]) -> None:
    """Record ``mmcv.ops.nms_rotated`` outputs, class-agnostic and per class.

    The per-class reference uses mmrotate's ``multiclass_nms_rotated`` trick: shift every box
    centre by ``label * (max_coordinate + 1)`` and run class-agnostic NMS. MMCV's own ``labels=``
    argument is not used, because its CPU and CUDA kernels both ignore the label column.

    Args:
        gen: Random generator.
        out: Fixture dictionary, updated in place.
    """
    from mmcv.ops import nms_rotated

    boxes = _random_obb(gen, 400, 300.0, 0.0, 4.0, 50.0)
    scores = torch.rand(400, generator=gen)
    labels = torch.randint(0, 5, (400,), generator=gen)
    out["nms/boxes"] = boxes
    out["nms/scores"] = scores
    out["nms/labels"] = labels
    max_coordinate = boxes[:, :2].max() + boxes[:, 2:4].max()
    shifted = boxes.clone()
    shifted[:, :2] += (labels.to(boxes) * (max_coordinate + 1))[:, None]
    for thr in (0.1, 0.3, 0.5, 0.7):
        _, keep = nms_rotated(boxes, scores, thr)
        out[f"nms/keep_{thr}"] = keep
        _, keep_labels = nms_rotated(shifted, scores, thr)
        out[f"nms/keep_labels_{thr}"] = keep_labels


def _dump_roi_align(gen: torch.Generator, out: dict[str, Any]) -> None:
    """Record ``mmcv.ops.roi_align_rotated`` outputs and feature gradients.

    Args:
        gen: Random generator.
        out: Fixture dictionary, updated in place.
    """
    from mmcv.ops import roi_align_rotated

    feat_h, feat_w = 24, 32
    features = torch.randn(2, 4, feat_h, feat_w, generator=gen)
    out["roi/features"] = features
    configs = [
        ((7, 7), 0.25, 2, True, True),
        ((7, 7), 0.25, 2, True, False),
        ((7, 7), 0.25, 2, False, True),
        ((5, 3), 0.125, 2, True, True),
        ((7, 7), 0.25, 1, True, True),
    ]
    for index, (size, scale, ratio, aligned, clockwise) in enumerate(configs):
        image_h, image_w = feat_h / scale, feat_w / scale
        boxes = _random_obb(gen, 48, 1.0, 0.0, 3.0 / scale, 12.0 / scale)
        boxes[:, 0] = torch.rand(48, generator=gen) * image_w * 1.1 - image_w * 0.05
        boxes[:, 1] = torch.rand(48, generator=gen) * image_h * 1.1 - image_h * 0.05
        batch = torch.randint(0, 2, (48, 1), generator=gen).float()
        rois = torch.cat((batch, boxes), dim=1)
        feats = features.clone().requires_grad_(True)
        pooled = roi_align_rotated(feats, rois, size, scale, ratio, aligned, clockwise)
        weights = torch.randn(pooled.shape, generator=gen)
        (pooled * weights).sum().backward()
        prefix = f"roi/{index}"
        out[f"{prefix}/rois"] = rois
        out[f"{prefix}/config"] = torch.tensor(
            [size[0], size[1], scale, ratio, float(aligned), float(clockwise)],
            dtype=torch.float64,
        )
        out[f"{prefix}/output"] = pooled.detach()
        out[f"{prefix}/grad_weights"] = weights
        assert feats.grad is not None
        out[f"{prefix}/features_grad"] = feats.grad.detach()


def _dump_transforms(gen: torch.Generator, transforms: ModuleType, out: dict[str, Any]) -> None:
    """Record mmrotate le90 box transform outputs.

    Args:
        gen: Random generator.
        transforms: The loaded mmrotate ``transforms`` module.
        out: Fixture dictionary, updated in place.
    """
    obbs = _random_obb(gen, 200, 500.0, 0.0, 2.0, 80.0).double()
    out["tf/obbs"] = obbs
    out["tf/obb2poly"] = transforms.obb2poly(obbs, "le90")
    polys = out["tf/obb2poly"]
    out["tf/poly2obb"] = transforms.poly2obb(polys, "le90")
    out["tf/obb2hbb"] = transforms.obb2hbb(obbs, "le90")
    hbbs = torch.cat(
        (torch.rand(100, 2, generator=gen) * 200, torch.rand(100, 2, generator=gen) * 50 + 1),
        dim=1,
    ).double()
    hbbs[:, 2:] += hbbs[:, :2]
    out["tf/hbbs"] = hbbs
    out["tf/hbb2obb"] = transforms.hbb2obb(hbbs, "le90")

    # Irregular quadrilaterals (perturbed rectangles), as found in raw annotations.
    jitter = (torch.rand(polys.shape, generator=gen, dtype=torch.float64) - 0.5) * 4.0
    quads = polys + jitter
    out["tf/quads"] = quads
    out["tf/poly2obb_quads"] = transforms.poly2obb(quads, "le90")
    out["tf/poly2obb_np"] = torch.tensor(
        np.stack([np.asarray(transforms.poly2obb_np(q.numpy().astype(np.float32), "le90")) for q in quads]),
        dtype=torch.float64,
    )

    img_shape = (600, 800)  # (height, width) as in mmrotate
    out["tf/flip_img_hw"] = torch.tensor(img_shape)
    flip = _load_pipeline_flip(transforms)
    for direction in ("horizontal", "vertical", "diagonal"):
        flipped = flip(obbs.numpy().copy(), img_shape, direction)
        out[f"tf/flip_{direction}"] = torch.as_tensor(flipped)


def _load_pipeline_flip(transforms: ModuleType) -> Callable[..., np.ndarray]:
    """Extract ``RRandomFlip.bbox_flip`` (le90) from mmrotate's training pipeline.

    The pipeline module imports mmdet, which the legacy environment does not install, so the
    method source is pulled out with :mod:`ast` and compiled on its own. The core
    ``bbox_flip`` in ``core/bbox/transforms.py`` is not used: it hardcodes ``version='oc'``.

    Args:
        transforms: The loaded mmrotate ``transforms`` module (provides ``norm_angle``).

    Returns:
        A function ``(bboxes, img_shape, direction) -> flipped`` on ``(N, 5)`` arrays.

    Raises:
        RuntimeError: If ``RRandomFlip.bbox_flip`` is not found.
    """
    path = REPO_ROOT / "legacy" / "mmrote_RS" / "mmrotate" / "datasets" / "pipelines" / "transforms.py"
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "RRandomFlip":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "bbox_flip":
                    namespace: dict[str, Any] = {"np": np, "norm_angle": transforms.norm_angle}
                    exec(compile(ast.Module([item], []), str(path), "exec"), namespace)
                    method = namespace["bbox_flip"]
                    owner = SimpleNamespace(version="le90")
                    return lambda b, shape, d: method(owner, b, shape, d)
    raise RuntimeError(f"RRandomFlip.bbox_flip not found in {path}")


@app.command(help="Dump MMCV / mmrotate parity fixtures for the eosgg tests.")
def dump(
    output: Annotated[
        Path, typer.Option(help="Where to write the fixture file.")
    ] = REPO_ROOT / "tests" / "fixtures" / "mmcv_parity_v1.pt",
    transforms_path: Annotated[
        Path, typer.Option(help="Path to mmrotate's core/bbox/transforms.py.")
    ] = REPO_ROOT / "legacy" / "mmrote_RS" / "mmrotate" / "core" / "bbox" / "transforms.py",
    seed: Annotated[int, typer.Option(help="Random seed for the generated inputs.")] = 0,
) -> None:
    """Generate inputs, run the legacy operators and save everything to ``output``.

    Args:
        output: Destination ``.pt`` file.
        transforms_path: Location of mmrotate's ``transforms.py``.
        seed: Seed of the input generator.
    """
    import mmcv

    gen = torch.Generator().manual_seed(seed)
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/seed": seed,
        "meta/torch": str(torch.__version__),
        "meta/mmcv": str(mmcv.__version__),
    }
    _dump_iou(gen, out)
    _dump_nms(gen, out)
    _dump_roi_align(gen, out)
    _dump_transforms(gen, _load_mmrotate_transforms(transforms_path), out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {len(out)} entries to {output}")


if __name__ == "__main__":
    app()
