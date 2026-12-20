r"""Dump horizontal-box (HBB) relation head reference outputs for the eosgg tests.

The STAR toolkit's HBB scene graph models (``LHBB_RPCM_*.pth``) run the same
``ROIRelationHead`` as the oriented ones with ``Type Large_RS_HBB``, on top of the HBB HOD-Net
(``TwoStageDetector_RS_HBB``, an mmdet Faster R-CNN from ``legacy/lib_mmdet``). This script
reuses the stubs, instrumentation and runner of ``dump_relation_fixtures.py`` (whose helpers
take the box type) and the HBB detector builders of ``dump_hbb_fixtures.py``, so run it with
the toolkit's mmdet fork::

    PYTHONPATH=legacy/lib_mmdet:legacy/mmrote_RS \\
        .venv-legacy/bin/python scripts/legacy/dump_hbb_relation_fixtures.py components

Commands:

- ``components``: a tiny PredCls and SGCls head (random weights, small widths, a 60-pair PPG
  budget) on random boxes. Small; committed.
- ``sgdet-components``: the legacy SGDet detection selection (``TwoStageDetector_RS_HBB.batch``
  on given detections), the two greedy class NMS on per-class boxes, and a tiny SGDet head
  whose PPG reads the ground-truth labels matched to the detections. Small; committed.
- ``checkpoint``: the real ``LHBB_RPCM_PredCls.pth`` / ``LHBB_RPCM_SGCls.pth`` on a whole STAR
  test image, for local tests.
- ``sgdet-checkpoint``: the real ``LHBB_RPCM_SGDet.pth`` end to end (HOD-Net, selection,
  relation head) on a whole STAR test image, for local tests (CPU: tens of minutes).

The ground-truth boxes are the polygons' enclosing horizontal boxes from the eosgg annotation
cache. The legacy loader read them from its ``.h5`` file instead, where they are rounded at a
third of the resolution; both runs here get the same boxes, so the comparison is unaffected.
"""

import functools
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Annotated, Any

import numpy as np
import torch
import typer
from torch import nn

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
LEGACY = REPO_ROOT / "legacy"
FIXTURE_VERSION = 1
TINY = {"pooling": 32, "hidden": 8, "embed": 10, "mlp": 16, "word": 12}
TINY_SUBS = {
    "self.mlp_dim = 2048": f"self.mlp_dim = {TINY['mlp']}",
    "self.embed_dim = 300": f"self.embed_dim = {TINY['word']}",
}
# lib_mmdet puts the background last; this moves it first (the legacy ``pos_HBB`` list).
BACKGROUND_LAST = [*range(1, 49), 0]

app = typer.Typer(add_completion=False, rich_markup_mode=None, no_args_is_help=True)


def _load(name: str) -> ModuleType:
    """Import a sibling script as a module.

    Args:
        name: Script stem, e.g. ``dump_relation_fixtures``.

    Returns:
        The module.
    """
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


HBB = _load("dump_hbb_fixtures")
REL = _load("dump_relation_fixtures")


def _random_hbb(count: int, width: int, height: int, gen: torch.Generator) -> torch.Tensor:
    """Random horizontal boxes inside an image, float16-representable.

    Args:
        count: Number of boxes.
        width: Image width.
        height: Image height.
        gen: Random generator.

    Returns:
        ``(count, 4)`` float32 boxes ``(x1, y1, x2, y2)``.
    """
    rand = torch.rand(count, 4, generator=gen)
    w = 4 + rand[:, 2] * 60
    h = 4 + rand[:, 3] * 60
    x1 = rand[:, 0] * (width - w)
    y1 = rand[:, 1] * (height - h)
    return torch.stack((x1, y1, x1 + w, y1 + h), dim=1).half().float()


def _clustered_hbb(
    count: int, clusters: int, width: int, height: int, gen: torch.Generator
) -> torch.Tensor:
    """Random horizontal boxes in a few tight clusters, so that many pairs overlap.

    Args:
        count: Boxes.
        clusters: Cluster centres.
        width: Image width.
        height: Image height.
        gen: Random generator.

    Returns:
        ``(count, 4)`` float32 boxes, float16-representable.
    """
    base = _random_hbb(clusters, width, height, gen)
    boxes = base[torch.randint(0, clusters, (count,), generator=gen)].clone()
    size = (boxes[:, 2:] - boxes[:, :2]).repeat(1, 2)
    boxes += torch.randn(count, 4, generator=gen) * size * 0.08
    boxes[:, 2:] = torch.maximum(boxes[:, 2:], boxes[:, :2] + 1)
    return boxes.half().float()


def _per_class_boxes(boxes: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Per-class boxes around each box, in the layout of the fork's ``multiclass_nms``.

    Args:
        boxes: ``(N, 4)`` boxes.
        gen: Random generator.

    Returns:
        ``(N, 49, 4)`` float16-representable boxes: column ``k`` is the class-``k`` box
        (``1 .. 48``) and column 0 a copy of column 1.
    """
    size = (boxes[:, 2:] - boxes[:, :2]).repeat(1, 2)[:, None]
    jitter = torch.randn(len(boxes), 48, 4, generator=gen) * size * 0.1
    per_class = boxes[:, None] + jitter
    per_class[..., 2:] = torch.maximum(per_class[..., 2:], per_class[..., :2] + 1)
    per_class = torch.cat((per_class[:, :1], per_class), dim=1)
    return per_class.half().float()


def _randomise_head(head: nn.Module, gen: torch.Generator) -> dict[str, torch.Tensor]:
    """Randomise a legacy relation head and round its state to float16 values.

    Args:
        head: Legacy ``ROIRelationHead``.
        gen: Random generator.

    Returns:
        The float16 state dict (the module keeps the rounded float32 values), without the
        oriented-box PPG (``PPG.``), which the HBB head never runs.
    """
    REL._detector_tools()._randomise(head, gen)
    with torch.no_grad():
        for sub in head.modules():
            if isinstance(sub, nn.BatchNorm1d | nn.BatchNorm2d):
                running_mean, running_var = sub.running_mean, sub.running_var
                assert running_mean is not None and running_var is not None
                mean = torch.randn(running_mean.shape, generator=gen) * 0.1
                var = 0.5 + torch.rand(running_var.shape, generator=gen)
                running_mean.copy_(mean.half().float())
                running_var.copy_(var.half().float())
    head.eval()
    state: dict[str, torch.Tensor] = REL._detector_tools()._half_state(head)
    return {k: v for k, v in state.items() if not k.startswith("PPG.")}


def _tiny_roi_head(gen: torch.Generator) -> tuple[Any, dict[str, torch.Tensor]]:
    """The tiny lib_mmdet ``StandardRoIHead`` of ``dump_hbb_fixtures``, randomised.

    Args:
        gen: Random generator.

    Returns:
        ``(roi_head, float16 state)``.
    """
    _, _, build_head = HBB._builders()
    roi_cfg = dict(HBB.ROI)
    roi_cfg["bbox_head"] = dict(roi_cfg["bbox_head"], fc_out_channels=TINY["pooling"])
    roi_head = build_head(roi_cfg)
    HBB.TOOLS._randomise(roi_head, gen)
    state: dict[str, torch.Tensor] = HBB.TOOLS._half_state(roi_head)
    return roi_head, state


def _features(width: int, height: int, gen: torch.Generator) -> list[torch.Tensor]:
    """Random float16-representable pyramid levels with 16 channels.

    Args:
        width: Input width.
        height: Input height.
        gen: Random generator.

    Returns:
        Five ``(1, 16, H / s, W / s)`` float32 levels, strides 4 to 64.
    """
    return [
        torch.randn(1, 16, height // s, width // s, generator=gen).half().float()
        for s in (4, 8, 16, 32, 64)
    ]


def _pack(out: dict[str, Any], key: str, masks: torch.Tensor) -> None:
    """Store binary masks bit-packed: ``key`` holds the bits, ``key + "/shape"`` the shape.

    Args:
        out: Fixture being built.
        key: Fixture key.
        masks: Binary masks of any shape.
    """
    bits = np.packbits(masks.numpy().astype(bool), axis=None)
    out[key] = torch.from_numpy(bits)
    out[f"{key}/shape"] = torch.tensor(masks.shape)


def _store_record(out: dict[str, Any], prefix: str, record: dict[str, Any]) -> None:
    """Copy a recorded run into the fixture; layout masks are bit-packed (see :func:`_pack`).

    Args:
        out: Fixture being built.
        prefix: Key prefix, e.g. ``"predcls/"``.
        record: Output of ``REL._run``.
    """
    for key, value in record.items():
        if key.startswith("rect_"):
            _pack(out, f"{prefix}{key}", value)
        else:
            out[f"{prefix}{key}"] = value


@app.command(help="Dump tiny random-weight HBB relation head fixtures (small, committed).")
def components(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "hbb_relation_parity_v1.pt"
    ),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump the tiny PredCls and SGCls fixture, semantic filter and PPG active.

    Args:
        output: Output file.
        seed: Random seed.
    """
    max_pairs = 60
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    np_gen = np.random.default_rng(seed)
    sf = np.asarray(json.loads((REL.REL_DIR / "SF_list.json").read_text()))
    allowed = sf.sum(-1) > 0

    roi_head, roi_state = _tiny_roi_head(gen)
    width_px, height_px = 256, 192
    features = _features(width_px, height_px, gen)
    boxes = _random_hbb(16, width_px, height_px, gen)
    boxes[3, 2] = boxes[3, 0]  # zero width
    boxes[7, 2:] = boxes[7, :2]  # a point: zero diagonal and area
    labels = torch.from_numpy(REL._tiny_labels(allowed, 16, np_gen))

    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/tiny": torch.tensor([TINY[k] for k in ("pooling", "hidden", "embed", "mlp", "word")]),
        "meta/max_pairs": max_pairs,
        "meta/image_size": torch.tensor([width_px, height_px]),
        "roi_head": roi_state,
        "features": [f.half() for f in features],
        "boxes": boxes,
        "labels": labels,
        "sf_allowed": torch.from_numpy(allowed),
    }
    for mode in ("predcls", "sgcls"):
        steps = 4  # the HBB scripts keep the YAML's feat_update_step for both tasks
        head_class, cfg = REL._setup_legacy(
            REL._overrides(mode, TINY["pooling"], steps, TINY, box="hbb"), TINY_SUBS, max_pairs
        )
        head = head_class(cfg, 16)
        out[f"{mode}/state"] = _randomise_head(head, gen)
        out[f"{mode}/steps"] = steps
        record = REL._run(
            head, roi_head, features, boxes, labels, (width_px, height_px), mode, box="hbb"
        )
        if mode == "sgcls" and torch.equal(record["ppg_features"], out["predcls/ppg_features"]):
            # The legacy SGCls PPG reads the ground-truth classes: the same features.
            del record["ppg_features"]
        _store_record(out, f"{mode}/", record)
        typer.echo(
            f"{mode}: {len(record['pairs_all'])} pairs -> {len(record['pairs_sema'])} after the "
            f"semantic filter -> {len(record['pairs_final'])} kept"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB)")


def _legacy_select(
    detector_cls: Any,  # noqa: ANN401 (the legacy class is untyped)
    detections: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    gt: tuple[torch.Tensor, torch.Tensor],
    full_size: tuple[int, int],
    scales: tuple[float, float],
) -> tuple[Any, list[float]]:
    """Run the legacy ``TwoStageDetector_RS_HBB.batch`` on given detections.

    Args:
        detector_cls: The legacy class.
        detections: ``(boxes (N, 4), scores, labels from 1, logits background first,
            per-class boxes (N, 49, 4))``.
        gt: ``(boxes (M, 4), labels)`` ground truth at full resolution.
        full_size: Full-resolution ``(W, H)``.
        scales: ``(w_scale, h_scale)`` from full resolution to the network input.

    Returns:
        ``(proposals, [w_f, h_f])`` as the legacy method returns them.
    """
    from maskrcnn_benchmark.structures.bounding_box import BoxList

    boxes, scores, labels, logits, per_class = detections
    results, cls_scores, per_cls = [], [], []
    for cls in range(1, 49):
        index = (labels == cls).nonzero().squeeze(1)
        index = index[scores[index].argsort(descending=True)]
        dets = torch.cat((boxes[index], scores[index, None]), dim=1)
        results.append(dets.numpy().astype(np.float32).reshape(-1, 5))
        cls_scores.append(logits[index][:, BACKGROUND_LAST].numpy().astype(np.float32))
        per_cls.append(per_class[index].numpy().astype(np.float32).reshape(-1, 49, 4))
    gt_boxes, gt_labels = gt
    width, height = full_size
    factor = torch.tensor([scales[0], scales[1]] * 2, dtype=torch.float32)
    target = BoxList(gt_boxes.clone(), (width, height), "xyxy")
    target.add_field("labels", gt_labels.clone())
    target.add_field("target1", BoxList(gt_boxes * factor, (width, height), "xyxy"))
    target.add_field("data", {"img_metas": [SimpleNamespace(data={})]})
    pad = (round(height * scales[1]), round(width * scales[0]), 3)
    target.add_field("data1", {"img_metas": [SimpleNamespace(data={"pad_shape": pad})]})
    target.add_field("relation", torch.zeros(0))
    relation_cfg = SimpleNamespace(PREDICTOR="RPCM")
    fake = SimpleNamespace(
        training=False,
        simple_test=lambda img, metas: ([results], cls_scores, per_cls),
        ori_cfg=SimpleNamespace(MODEL=SimpleNamespace(ROI_RELATION_HEAD=relation_cfg)),
    )
    fake.find_zero_area_boxes_optimized = functools.partial(
        detector_cls.find_zero_area_boxes_optimized, fake
    )
    proposals, factors = detector_cls.batch(fake, torch.zeros(1, 3, height, width), [target])
    return proposals, factors


@app.command("sgdet-components", help="Dump tiny HBB SGDet fixtures (small, committed).")
def sgdet_components(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "hbb_sgdet_parity_v1.pt"
    ),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump the HBB SGDet fixture: detection selection, the two class NMS, and a tiny head.

    Args:
        output: Output file.
        seed: Random seed.
    """
    max_pairs = 60
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    head_class, cfg = REL._setup_legacy(
        REL._overrides("sgdet", TINY["pooling"], 3, TINY, box="hbb"), TINY_SUBS, max_pairs
    )
    detector_cls = HBB._legacy_hbb_class()
    utils = importlib.import_module(f"{REL.REL}.utils_relation")
    rpcm_class = sys.modules[f"{REL.REL}.roi_relation_predictors"].RPCM
    out: dict[str, Any] = {"meta/fixture_version": FIXTURE_VERSION}
    full_w, full_h, scales = 768, 576, (1 / 3, 0.34)

    # 1. Detection selection: score cascade, class-major order, zero-area boxes, GT matching.
    def case(scores: list[float], labels: list[int], degenerate: dict[int, str] | None = None) -> None:
        n = len(scores)
        boxes = _random_hbb(n, full_w, full_h, gen)
        for row, kind in (degenerate or {}).items():
            if kind in ("w", "point"):
                boxes[row, 2] = boxes[row, 0]
            if kind in ("h", "point"):
                boxes[row, 3] = boxes[row, 1]
        det = (
            boxes,
            torch.tensor(scores, dtype=torch.float32),
            torch.tensor(labels),
            torch.randn(n, 49, generator=gen).half().float(),
            _per_class_boxes(boxes, gen),
        )
        # GT: slightly moved copies of the first half (IoU above and below 0.5), plus others.
        shift = torch.tensor([3.0, 2.0, 3.0, 2.0])
        moved = torch.cat((boxes[: n // 2] + shift, boxes[: n // 2] * 1.3))
        gt_boxes = torch.cat((moved, _random_hbb(3, full_w, full_h, gen))).half().float()
        gt = (gt_boxes, torch.randint(1, 49, (len(gt_boxes),), generator=gen))
        proposals, factors = _legacy_select(detector_cls, det, gt, (full_w, full_h), scales)
        key = f"select/{len([k for k in out if k.endswith('/in_boxes')])}"
        out[f"{key}/in_boxes"], out[f"{key}/in_scores"] = det[0], det[1]
        out[f"{key}/in_labels"], out[f"{key}/in_logits"] = det[2], det[3]
        out[f"{key}/in_per_class"] = det[4]
        out[f"{key}/gt_boxes"], out[f"{key}/gt_labels"] = gt
        out[f"{key}/per_class"] = proposals.get_field("boxes_per_cls").clone()
        out[f"{key}/bbox"] = proposals.bbox.clone()
        for field in ("predict_logits", "pred_labels", "pred_scores", "labels"):
            out[f"{key}/{field}"] = proposals.get_field(field).clone()
        out[f"{key}/factors"] = torch.tensor(factors, dtype=torch.float64)

    case([0.9, 0.35, 0.8, 0.5, 0.1, 0.02], [3, 7, 3, 12, 7, 20])
    case([0.9, 0.5, 0.15, 0.05], [5, 5, 9, 2])  # second class only from 0.1
    case([0.8, 0.0002, 0.25], [11, 11, 11])  # one class at every threshold
    case([0.9, 0.7, 0.6, 0.4, 0.3], [1, 2, 2, 4, 4], {1: "w", 3: "h"})  # zero area
    case([0.9, 0.7, 0.6, 0.4], [1, 2, 3, 4], {2: "point"})

    # 2. The two greedy class NMS on per-class boxes of clustered detections.
    for index, (count, clusters) in enumerate(((12, 3), (40, 6), (25, 25))):
        boxes = _clustered_hbb(count, clusters, full_w, full_h, gen)
        per_class = _per_class_boxes(boxes, gen)
        logits = (torch.randn(count, 49, generator=gen) * 2).half().float()
        post = utils.obj_prediction_nms(per_class, logits, 0.5)
        fake = SimpleNamespace(type="Large_RS_HBB", nms_thresh=0.5)
        decoder = rpcm_class.nms_per_cls(fake, logits, [per_class], [count])
        out[f"nms/{index}/per_class"], out[f"nms/{index}/logits"] = per_class, logits
        out[f"nms/{index}/post"], out[f"nms/{index}/decoder"] = post.clone(), decoder.clone()
        if index == 0:  # (N, N, 49) floats: only the smallest case, to keep the file small
            out[f"nms/{index}/overlaps"] = utils.nms_overlaps(per_class).clone()

    # 3. A tiny relation head in SGDet mode, fed by the legacy selection; PPG prunes on the
    # ground-truth labels matched to the detections (some unmatched, label 0).
    roi_head, roi_state = _tiny_roi_head(gen)
    width_px, height_px = 256, 192
    features = _features(width_px, height_px, gen)
    count = 20
    boxes = _clustered_hbb(count, 8, full_w, full_h, gen)
    det = (
        boxes,
        torch.rand(count, generator=gen).half().float(),
        torch.randint(1, 7, (count,), generator=gen),
        (torch.randn(count, 49, generator=gen) * 2).half().float(),
        _per_class_boxes(boxes, gen),
    )
    gt = (boxes[:8].clone(), torch.randint(1, 49, (8,), generator=gen))
    proposals, factors = _legacy_select(detector_cls, det, gt, (full_w, full_h), scales)
    head = head_class(cfg, 16)
    state = _randomise_head(head, gen)
    record = REL._run(
        head,
        roi_head,
        features,
        proposals.bbox,
        proposals.get_field("labels"),
        (width_px, height_px),
        "sgdet",
        proposal_in=proposals,
        scale=factors,
        box="hbb",
    )
    out["head/state"] = state
    out["head/tiny"] = torch.tensor([TINY[k] for k in ("pooling", "hidden", "embed", "mlp", "word")])
    out["head/max_pairs"] = max_pairs
    out["head/roi_head"] = roi_state
    out["head/features"] = [f.half() for f in features]
    out["head/image_size"] = torch.tensor([width_px, height_px])
    out["head/det_boxes"], out["head/det_scores"] = det[0], det[1]
    out["head/det_labels"], out["head/det_logits"] = det[2], det[3]
    out["head/det_per_class"] = det[4]
    out["head/gt_boxes"], out["head/gt_labels"] = gt
    out["head/factors"] = torch.tensor(factors, dtype=torch.float64)
    out["head/bbox"] = proposals.bbox.clone()
    out["head/matched_labels"] = proposals.get_field("labels").clone()
    _store_record(out, "head/", record)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): head on {len(proposals)} of "
        f"{count} detections, {len(record['pairs_all'])} pairs -> "
        f"{len(record['pairs_final'])} kept"
    )


def _ground_truth(cache: Path, image: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Enclosing horizontal boxes and labels of an image's annotated objects.

    Args:
        cache: eosgg HDF5 annotation cache.
        image: Image file name, e.g. ``0701.png``.

    Returns:
        ``(boxes (N, 4) float32, labels (N,) int64, relative file name)``.
    """
    polygons, labels, file_name = REL._read_ground_truth(cache, image)
    points = np.asarray(polygons, dtype=np.float32).reshape(-1, 4, 2)
    boxes = np.concatenate((points.min(axis=1), points.max(axis=1)), axis=1)
    return boxes.astype(np.float32), np.asarray(labels, dtype=np.int64), file_name


def _pipeline(img: np.ndarray, boxes: np.ndarray, labels: np.ndarray, resize: bool) -> dict[str, Any]:
    """The legacy HBB test pipeline: ``Resize`` to 1024 (keep ratio), ``Normalize``, ``Pad``.

    Args:
        img: ``(H, W, 3)`` BGR image (mmcv's ``imread``).
        boxes: ``(N, 4)`` ground-truth boxes in image pixels.
        labels: ``(N,)`` labels.
        resize: Resize to 1024 first (``False``: the full-resolution SGDet input).

    Returns:
        The transformed mmdet results.
    """
    from mmdet.datasets.pipelines import Normalize, Pad, Resize

    tools = HBB.TOOLS
    results: dict[str, Any] = {
        "img": img.copy(),
        "img_shape": img.shape,
        "ori_shape": img.shape,
        "img_fields": ["img"],
        "gt_bboxes": boxes.copy(),
        "gt_labels": labels.copy(),
        "bbox_fields": ["gt_bboxes"],
        "scale": (1024, 1024),
        "flip": False,
        "flip_direction": None,
    }
    steps = [Normalize(mean=tools.MEAN, std=tools.STD, to_rgb=True), Pad(size_divisor=32)]
    for transform in ([Resize(keep_ratio=True)] if resize else []) + steps:
        results = transform(results)
    return results


def _relation_head(state: dict[str, torch.Tensor], mode: str, steps: int) -> Any:  # noqa: ANN401
    """Build the full-size legacy relation head and load the checkpoint's weights.

    Args:
        state: Full checkpoint state dict.
        mode: ``predcls``, ``sgcls`` or ``sgdet``.
        steps: GCN update steps.

    Returns:
        The legacy ``ROIRelationHead`` in eval mode.
    """
    head_class, cfg = REL._setup_legacy(REL._overrides(mode, 4096, steps, None, box="hbb"), {}, None)
    head = head_class(cfg, 256)
    prefix = "roi_heads.relation."
    sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    missing, unexpected = head.load_state_dict(sub, strict=False)
    typer.echo(
        f"relation head: missing {sorted({k.split('.')[0] for k in missing})}, unexpected "
        f"{sorted({'.'.join(k.split('.')[:2]) for k in unexpected})}"
    )
    head.eval()
    return head


def _store_big(out: dict[str, Any], record: dict[str, Any]) -> None:
    """Copy a real-weight run into the fixture, sampling the large feature matrices.

    Args:
        out: Fixture being built.
        record: Output of ``REL._run``.
    """
    tools = HBB.TOOLS
    for key, value in record.items():
        if key in {"union_features", "rel_feats_in", "rel_feats_gcn"}:
            tools._store(out, key, value, limit=0, samples=8192)
            out[f"{key}/rows"] = value[:64].clone()
        elif key.startswith("rect_"):
            _pack(out, key, value)
        else:
            out[key] = value


@app.command(help="Run the real HBB RPCM PredCls / SGCls model on a whole STAR test image.")
def checkpoint(
    relation: Annotated[Path, typer.Argument(exists=True, help="LHBB_RPCM_<mode>.pth")],
    dataset: Annotated[Path, typer.Argument(exists=True, help="Folder holding STAR-object/.")],
    cache: Annotated[Path, typer.Argument(exists=True, help="eosgg annotation cache (.h5).")],
    mode: Annotated[str, typer.Option(help="predcls or sgcls.")] = "predcls",
    image: Annotated[str, typer.Option(help="Test image file name.")] = "0701.png",
    output: Annotated[Path | None, typer.Option(help="Fixture file to write.")] = None,
) -> None:
    """Dump the real-weight PredCls / SGCls fixture.

    The detector (branch 0, for the features and the ``OBj`` RoI head) and the relation head
    both come from the RPCM checkpoint.

    Args:
        relation: RPCM checkpoint of the mode.
        dataset: STAR root.
        cache: Annotation cache.
        mode: Task.
        image: Image file name.
        output: Output file (default ``data/processed/hbb_rpcm_<mode>_parity_v1.pt``).
    """
    import mmcv

    output = output or REPO_ROOT / "data" / "processed" / f"hbb_rpcm_{mode}_parity_v1.pt"
    gt, labels, file_name = _ground_truth(cache, image)
    backbone, neck, _, roi_head = HBB._branches(relation)[0]
    meta = _pipeline(mmcv.imread(str(dataset / file_name)), gt, labels, resize=True)
    tensor = torch.from_numpy(meta["img"].copy()).permute(2, 0, 1)[None].float()
    boxes = torch.from_numpy(meta["gt_bboxes"]).float()
    height, width = tensor.shape[-2:]

    state = torch.load(relation, map_location="cpu")["state_dict"]
    head = _relation_head(state, mode, 4)
    del state
    with torch.no_grad():
        features = neck(backbone(tensor))
    record = REL._run(
        head, roi_head, list(features), boxes, torch.from_numpy(labels), (width, height), mode,
        box="hbb",
    )  # fmt: skip
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/image": file_name,
        "meta/mode": mode,
        "meta/steps": 4,
        "meta/scale_factor": torch.tensor(np.asarray(meta["scale_factor"], dtype=np.float64)),
        "meta/img_shape": torch.tensor(meta["img_shape"][:2]),
        "meta/ori_shape": torch.tensor(meta["ori_shape"][:2]),
        "input": tensor,
        "gt_boxes": torch.from_numpy(gt),
        "boxes": boxes,
        "labels": torch.from_numpy(labels),
    }
    _store_big(out, record)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): {len(boxes)} objects, "
        f"{len(record['pairs_all'])} pairs -> {len(record['pairs_sema'])} -> "
        f"{len(record['pairs_final'])}"
    )


@app.command("sgdet-checkpoint", help="Run the real HBB RPCM SGDet model on a whole STAR image.")
def sgdet_checkpoint(
    relation: Annotated[Path, typer.Argument(exists=True, help="LHBB_RPCM_SGDet.pth")],
    dataset: Annotated[Path, typer.Argument(exists=True, help="Folder holding STAR-object/.")],
    cache: Annotated[Path, typer.Argument(exists=True, help="eosgg annotation cache (.h5).")],
    image: Annotated[
        str, typer.Option(help="Test image file name (0717 has enough detections for PPG).")
    ] = "0717.png",
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "data" / "processed" / "hbb_rpcm_sgdet_parity_v1.pt"
    ),
) -> None:
    """Dump the real-weight SGDet fixture.

    Runs ``TwoStageDetector_RS_HBB.batch`` (HBB HOD-Net ``simple_test`` on the full image
    padded to 32, then the legacy detection selection and ground-truth matching) and the
    relation head on the 1024-pixel input, all with the checkpoint's own weights.

    Args:
        relation: RPCM SGDet checkpoint (holds HOD-Net and the relation head).
        dataset: STAR root.
        cache: Annotation cache.
        image: Image file name.
        output: Output file.
    """
    import mmcv

    detector_cls = HBB._legacy_hbb_class()
    state = torch.load(relation, map_location="cpu")["state_dict"]
    head = _relation_head(state, "sgdet", 3)  # puts the legacy toolkit on the path
    del state
    from maskrcnn_benchmark.structures.bounding_box import BoxList
    torch.Tensor.cuda = lambda self, *args, **kwargs: self  # type: ignore[method-assign]
    gt, labels, file_name = _ground_truth(cache, image)
    img = mmcv.imread(str(dataset / file_name))
    full = _pipeline(img, gt, labels, resize=False)
    small = _pipeline(img, gt, labels, resize=True)
    full_tensor = torch.from_numpy(full["img"].copy()).permute(2, 0, 1)[None].float()
    small_tensor = torch.from_numpy(small["img"].copy()).permute(2, 0, 1)[None].float()
    small_h, small_w = small_tensor.shape[-2:]

    branches = HBB._branches(relation)
    detector = detector_cls.__new__(detector_cls)
    nn.Module.__init__(detector)
    detector.all_extract_feat = [nn.Sequential(b, n) for b, n, _, _ in branches]
    detector.all_RPN = [rpn for _, _, rpn, _ in branches]
    detector.all_ROI = [roi for _, _, _, roi in branches]
    detector.extract_feat = detector.all_extract_feat[0]
    detector.rpn_head = detector.all_RPN[0]
    detector.roi_head = detector.all_ROI[0]
    detector.training = False
    relation_cfg = SimpleNamespace(PREDICTOR="RPCM")
    detector.ori_cfg = SimpleNamespace(MODEL=SimpleNamespace(ROI_RELATION_HEAD=relation_cfg))
    raw: dict[str, Any] = {}
    simple_test = detector.simple_test

    def recorded(img: torch.Tensor, metas: Any) -> Any:  # noqa: ANN401 (legacy values)
        """Call ``simple_test`` and keep its per-class output (``batch`` edits it in place).

        Args:
            img: Input image.
            metas: Image metas.

        Returns:
            The original output.
        """
        result = simple_test(img, metas)
        per_class, logits, boxes = result
        raw["dets"] = torch.from_numpy(np.concatenate(per_class[0]).copy())
        raw["labels"] = torch.cat(
            [torch.full((len(d),), c + 1, dtype=torch.int64) for c, d in enumerate(per_class[0])]
        )
        # Classes without detections hold empty lists (``hs_all``).
        logits_2d = np.concatenate([a for a in logits if len(a)])
        raw["logits"] = torch.from_numpy(logits_2d.copy())[:, [48, *range(48)]]
        raw["per_class"] = torch.from_numpy(np.concatenate([a for a in boxes if len(a)]).copy())
        return result

    detector.simple_test = recorded

    height, width = img.shape[:2]
    target = BoxList(torch.from_numpy(gt), (width, height), "xyxy")
    target.add_field("labels", torch.from_numpy(labels))
    target.add_field(
        "target1", BoxList(torch.from_numpy(small["gt_bboxes"]), (small_w, small_h), "xyxy")
    )
    target.add_field("data", {"img_metas": [SimpleNamespace(data={})]})
    pad_shape = small["pad_shape"]
    target.add_field("data1", {"img_metas": [SimpleNamespace(data={"pad_shape": pad_shape})]})
    target.add_field("relation", torch.zeros(0))
    with torch.no_grad():
        proposals, factors = detector.batch(full_tensor, [target])
        features = detector.all_extract_feat[0](small_tensor)
    record = REL._run(
        head,
        detector.all_ROI[0],
        list(features),
        proposals.bbox,
        proposals.get_field("labels"),
        (small_w, small_h),
        "sgdet",
        proposal_in=proposals,
        scale=factors,
        box="hbb",
    )
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/image": file_name,
        "meta/full_shape": torch.tensor(full["pad_shape"][:2]),
        "input": small_tensor,
        "gt_boxes": torch.from_numpy(gt),
        "gt_labels": torch.from_numpy(labels),
        # HOD-Net's output, class by class: boxes and scores, classes, logits (background
        # first) and per-class boxes, before the selection.
        **{f"raw/{k}": v for k, v in raw.items()},
        "det_per_class": proposals.get_field("boxes_per_cls").clone(),
        "det_logits": proposals.get_field("predict_logits").clone(),
        "matched_labels": proposals.get_field("labels").clone(),
        "bbox": proposals.bbox.clone(),
        "factors": torch.tensor(factors, dtype=torch.float64),
    }
    _store_big(out, record)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): {len(proposals)} detections, "
        f"{len(record['pairs_all'])} pairs -> {len(record['pairs_final'])}"
    )


if __name__ == "__main__":
    app()
