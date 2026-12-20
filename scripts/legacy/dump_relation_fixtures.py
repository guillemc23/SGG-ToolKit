r"""Dump legacy relation head (PPG, semantic filter, RPCM) reference outputs for the eosgg tests.

Runs only in the legacy environment (``scripts/legacy/setup_env.sh``). It executes the STAR
toolkit's own ``ROIRelationHead.forward`` for oriented boxes in PredCls or SGCls mode, with an
mmrotate Oriented R-CNN RoI head as the ``OBj`` detector it reads object and union features
from, exactly as ``RotatedTwoStageDetector_Mul.forward`` calls it.

The legacy package cannot be imported as a whole (compiled extensions, every SGG model, GloVe
files), so the ``maskrcnn_benchmark`` packages are registered as bare packages whose
``__init__`` files never run, the real relation-head modules are imported from their files, and
only what the oriented PredCls / SGCls path never touches is stubbed:

- ``maskrcnn_benchmark.layers`` (compiled ops), ``.data`` (dataset statistics: only the class
  counts are read), the box / attribute feature extractor factories (unused for oriented boxes:
  object and union features come from the detector), the loss factory (training only);
- ``roi_relation_predictors``, rebuilt from the ``RPCM``, ``MLP`` and ``fusion_func`` sources of
  that file (it imports every other SGG model);
- GloVe vectors (random: the checkpoint overwrites the embeddings) and ``.cuda()`` calls (this
  environment is CPU only).

Four commands:

- ``components``: a tiny version (same code, smaller widths substituted into the sources, a
  60-pair PPG budget instead of 10,000) with random weights. Small enough to commit.
- ``raster``: ``cv2.fillPoly`` layout masks of random rotated boxes, rounded the way the
  relation head rounds them, plus hand-made edge cases (committed).
- ``resize``: ``cv2.resize`` (``INTER_LINEAR``, uint8) of random images, shrunk and enlarged, as
  mmcv's ``imrescale`` does in the legacy test pipeline (committed).
- ``checkpoint``: the real RPCM weights and HOD-Net branch 0 on a whole STAR test image, for
  local tests.

Usage::

    PYTHONPATH=legacy/mmdetection_RS:legacy/mmrote_RS \\
        .venv-legacy/bin/python scripts/legacy/dump_relation_fixtures.py components
"""

import ast
import functools
import importlib
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any

import numpy as np
import torch
import typer
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY = REPO_ROOT / "legacy"
MB = LEGACY / "maskrcnn_benchmark"
REL_DIR = MB / "modeling" / "roi_heads" / "relation_head"
REL = "maskrcnn_benchmark.modeling.roi_heads.relation_head"
FIXTURE_VERSION = 1
NUM_OBJ = 49  # with background
NUM_REL = 59  # with background
# mmrotate puts the background last; this moves it first (the legacy ``POS`` list).
POS = [48, *range(48)]

app = typer.Typer(add_completion=False, rich_markup_mode=None, no_args_is_help=True)


def _load_file(name: str, path: Path) -> ModuleType:
    """Import a Python file as a module under ``name``.

    Args:
        name: Module name to register.
        path: Source file.

    Returns:
        The module.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_source(name: str, path: Path, replacements: dict[str, str]) -> ModuleType:
    """Import a Python file after textual substitutions (each must match exactly once).

    Args:
        name: Module name to register.
        path: Source file.
        replacements: ``old -> new`` substitutions.

    Returns:
        The module.
    """
    source = path.read_text()
    for old, new in replacements.items():
        assert source.count(old) == 1, (path.name, old, source.count(old))
        source = source.replace(old, new)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def _package(name: str, path: Path | None = None, **attrs: Any) -> ModuleType:  # noqa: ANN401
    """Register a package (or plain module) without running any ``__init__``.

    Args:
        name: Module name.
        path: Real directory, so that its submodules import from their files.
        **attrs: Attributes of the module.

    Returns:
        The module.
    """
    module = ModuleType(name)
    module.__path__ = [str(path)] if path is not None else []
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


def _detector_tools() -> ModuleType:
    """Import ``dump_detector_fixtures.py`` for its mmrotate builders and fixture helpers.

    Returns:
        The module.
    """
    return _load_file(
        "dump_detector_fixtures", Path(__file__).with_name("dump_detector_fixtures.py")
    )


class _BoxExtractorStub(nn.Module):
    """Stand-in for the unused maskrcnn box feature extractor; only ``out_channels`` is read."""

    def __init__(self, out_channels: int) -> None:
        """Store the width.

        Args:
            out_channels: Object feature width (the detector's shared FC width).
        """
        super().__init__()
        self.out_channels = out_channels


def _predictor_source(substitutions: dict[str, str]) -> str:
    """Rebuild a ``roi_relation_predictors`` module with only what RPCM needs.

    Args:
        substitutions: Textual substitutions applied to the RPCM class source.

    Returns:
        Module source.
    """
    path = REL_DIR / "roi_relation_predictors.py"
    source = path.read_text()
    tree = ast.parse(source)
    wanted = {"RPCM", "MLP", "fusion_func", "make_roi_relation_predictor"}
    parts: list[str] = []
    seen: set[str] = set()
    for node in tree.body:
        name = getattr(node, "name", None)
        if name in wanted and name not in seen:
            seen.add(name)
            segment = ast.get_source_segment(source, node)
            assert segment is not None
            decorators = "".join(
                f"@{ast.get_source_segment(source, d)}\n"
                for d in getattr(node, "decorator_list", [])
            )
            parts.append(decorators + segment)
    assert seen == wanted, seen
    body = "\n\n\n".join(parts)
    for old, new in substitutions.items():
        assert body.count(old) == 1, (old, body.count(old))
        body = body.replace(old, new)
    header = f"""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans
from maskrcnn_benchmark.modeling import registry
from maskrcnn_benchmark.modeling.utils import cat
from maskrcnn_benchmark.modeling.make_layers import make_fc
from maskrcnn_benchmark.config import cfg
from {REL}.model_msg_passing import PairwiseFeatureExtractor
from {REL}.agcn import _GraphConvolutionLayer_Collect, _GraphConvolutionLayer_Update
from {REL}.utils_motifs import (
    to_onehot, encode_box_info, encode_orientedbox_info, nms_overlaps, obj_edge_vectors,
    rel_vectors,
)
from {REL}.utils_relation import nms_overlaps_rotated
from {REL}.modules.bias_module import build_bias_module
Tensor = torch.Tensor
"""
    return header + "\n\n" + body + "\n"


def _legacy_config(overrides: list[str]) -> Any:  # noqa: ANN401 (yacs CfgNode is untyped)
    """Build the legacy yacs config: defaults, the relation YAML, then overrides.

    Args:
        overrides: ``KEY VALUE`` pairs, as on the legacy command line.

    Returns:
        Frozen config.
    """
    defaults = _load_file("legacy_config_defaults", MB / "config" / "defaults.py")
    cfg = defaults._C.clone()
    cfg.merge_from_file(str(LEGACY / "configs" / "e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml"))
    cfg.merge_from_list(overrides)
    cfg.freeze()
    return cfg


def _setup_legacy(
    overrides: list[str], predictor_subs: dict[str, str], max_pairs: int | None
) -> tuple[Any, Any]:
    """Register the legacy packages and stubs, and import ``ROIRelationHead``.

    Args:
        overrides: Legacy config overrides.
        predictor_subs: Substitutions in the RPCM source (tiny widths).
        max_pairs: Pair budget substituted for the hard-coded 10,000 (in the head and both PPG
            modules), or ``None`` to keep it.

    Returns:
        ``(ROIRelationHead class, config)``.
    """
    # CPU-only environment: the legacy code calls .cuda() unconditionally.
    torch.Tensor.cuda = lambda self, *a, **k: self  # type: ignore[method-assign]
    nn.Module.cuda = lambda self, *a, **k: self  # type: ignore[method-assign]
    torch.load = functools.partial(torch.load, map_location="cpu")

    for name in [
        n for n in sys.modules if n.startswith("maskrcnn_benchmark.") or n == "maskrcnn_benchmark"
    ]:
        if not name.startswith("maskrcnn_benchmark.modeling.detector"):
            del sys.modules[name]
    cfg = _legacy_config(overrides)
    for name, path in {
        "maskrcnn_benchmark": MB,
        "maskrcnn_benchmark.modeling": MB / "modeling",
        "maskrcnn_benchmark.modeling.roi_heads": MB / "modeling" / "roi_heads",
        REL: REL_DIR,
        f"{REL}.modules": REL_DIR / "modules",
        "maskrcnn_benchmark.structures": MB / "structures",
        "maskrcnn_benchmark.utils": MB / "utils",
    }.items():
        _package(name, path)
    _package("maskrcnn_benchmark.config", cfg=cfg)
    _package(
        "maskrcnn_benchmark.layers",
        nms=None,
        Conv2d=nn.Conv2d,
        Label_Smoothing_Regression=None,
    )
    stats = {
        "obj_classes": [f"obj{i}" for i in range(NUM_OBJ)],
        "rel_classes": [f"rel{i}" for i in range(NUM_REL)],
        "att_classes": [f"att{i}" for i in range(201)],
    }
    _package("maskrcnn_benchmark.data", get_dataset_statistics=lambda config: stats)
    _package("maskrcnn_benchmark.modeling.backbone")
    _package("maskrcnn_benchmark.modeling.backbone.resnet")
    _package("maskrcnn_benchmark.modeling.poolers", Pooler=None)
    width = cfg.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM
    _package("maskrcnn_benchmark.modeling.roi_heads.box_head")
    _package(
        "maskrcnn_benchmark.modeling.roi_heads.box_head.roi_box_feature_extractors",
        make_roi_box_feature_extractor=lambda *a, **k: _BoxExtractorStub(width),
    )
    _package("maskrcnn_benchmark.modeling.roi_heads.attribute_head")
    _package(
        "maskrcnn_benchmark.modeling.roi_heads.attribute_head.roi_attribute_feature_extractors",
        make_roi_attribute_feature_extractor=None,
    )
    _package(f"{REL}.loss", make_roi_relation_loss_evaluator=lambda config: None)
    _package(f"{REL}.modules.bias_module", build_bias_module=lambda config, statistics: None)

    # GloVe: random vectors (the trained embeddings come from the checkpoint).
    motifs: Any = importlib.import_module(f"{REL}.utils_motifs")

    def vectors(names: list[str], *args: Any, wv_dim: int = 300, **kwargs: Any) -> torch.Tensor:  # noqa: ANN401
        """Random word vectors instead of GloVe.

        Args:
            names: Class names.
            *args: Ignored.
            wv_dim: Vector width.
            **kwargs: Ignored.

        Returns:
            ``(len(names), wv_dim)`` vectors.
        """
        return torch.randn(len(names), wv_dim)

    motifs.obj_edge_vectors = vectors
    motifs.rel_vectors = vectors

    predictors = ModuleType(f"{REL}.roi_relation_predictors")
    predictors.__package__ = REL
    sys.modules[predictors.__name__] = predictors
    exec(
        compile(_predictor_source(predictor_subs), "roi_relation_predictors.py", "exec"),
        predictors.__dict__,
    )

    if max_pairs is not None:
        # PPG_HBB.py also holds a commented-out copy of the line: match the live indentation.
        budget = "\n        values, indices = torch.topk(loss, {},"
        for name in ("PPG", "PPG_HBB"):
            _load_source(
                f"{REL}.{name}",
                REL_DIR / f"{name}.py",
                {budget.format(10000): budget.format(max_pairs)},
            )
        head_module = _load_source(
            f"{REL}.relation_head",
            REL_DIR / "relation_head.py",
            {"if len(rel_pair_idxs[0]) > 10000 :": f"if len(rel_pair_idxs[0]) > {max_pairs} :"},
        )
    else:
        head_module = importlib.import_module(f"{REL}.relation_head")
    return head_module.ROIRelationHead, cfg


def _overrides(
    mode: str, width: int, steps: int, tiny: dict[str, int] | None, box: str = "obb"
) -> list[str]:
    """Legacy command-line overrides for the RPCM test scripts.

    Both SGDet scripts turn the semantic filter off. The oriented one
    (``LOBB_RPCM_sgdet_train.sh``) sets ``filter_method CF_filter``, which matches no pruning
    branch: every pair is kept. The horizontal one (``LHBB_RPCM_sgdet_train.sh``) keeps the
    YAML's ``PPG``.

    Args:
        mode: ``predcls``, ``sgcls`` or ``sgdet``.
        width: Object feature width (detector FC width).
        steps: GCN update steps (``feat_update_step``).
        tiny: Small widths for the component fixture, or ``None``.
        box: ``obb`` (``Type Large_RS_OBB``) or ``hbb`` (``Type Large_RS_HBB``).

    Returns:
        ``KEY VALUE`` list.
    """
    sgdet = mode == "sgdet"
    no_pruning = sgdet and box == "obb"
    out = [
        "MODEL.ROI_RELATION_HEAD.USE_GT_BOX", str(not sgdet),
        "MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL", str(mode == "predcls"),
        "MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS", "False",
        "MODEL.ROI_RELATION_HEAD.PREDICTOR", "RPCM",
        "MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM", str(width),
        "Type", "Large_RS_HBB" if box == "hbb" else "Large_RS_OBB",
        "filter_method", "CF_filter" if no_pruning else "PPG",
        "Sema_F", str(not sgdet),
        "feat_update_step", str(steps),
    ]  # fmt: skip
    if tiny is not None:
        out += [
            "MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM", str(tiny["pooling"]),
            "MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM", str(tiny["hidden"]),
            "MODEL.ROI_RELATION_HEAD.EMBED_DIM", str(tiny["embed"]),
        ]  # fmt: skip
    return out


class Recorder:
    """Wrap legacy methods to record their inputs and outputs."""

    def __init__(self) -> None:
        """Start empty."""
        self.data: dict[str, Any] = {}

    def wrap(
        self,
        owner: Any,  # noqa: ANN401
        name: str,
        record: Callable[[dict[str, Any], tuple[Any, ...], dict[str, Any], Any], None],
    ) -> None:
        """Replace ``owner.name`` with a recording wrapper.

        Args:
            owner: Object or module holding the callable.
            name: Attribute name.
            record: ``record(data, args, kwargs, result)``.
        """
        original = getattr(owner, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            """Call the original and record.

            Args:
                *args: Positional arguments.
                **kwargs: Keyword arguments.

            Returns:
                The original result.
            """
            result = original(*args, **kwargs)
            record(self.data, args, kwargs, result)
            return result

        setattr(owner, name, wrapper)


def _instrument(head: Any, recorder: Recorder, box: str = "obb") -> None:  # noqa: ANN401
    """Record the relation head's intermediate results.

    Args:
        head: Legacy ``ROIRelationHead``.
        recorder: Recorder that receives them.
        box: ``obb`` or ``hbb``: which PPG and layout-mask code to record.
    """
    feats_module = sys.modules[f"{REL}.roi_relation_feature_extractors"]

    def pairs_all(
        data: dict[str, Any],
        args: tuple[Any, ...],
        kw: dict[str, Any],
        res: Any,  # noqa: ANN401 (legacy return values are untyped)
    ) -> None:
        data["pairs_all"] = res[0].clone()

    def pairs_sema(
        data: dict[str, Any],
        args: tuple[Any, ...],
        kw: dict[str, Any],
        res: Any,  # noqa: ANN401 (legacy return values are untyped)
    ) -> None:
        data["pairs_sema"] = res[0].clone()

    def ppg_features(
        data: dict[str, Any],
        args: tuple[Any, ...],
        kw: dict[str, Any],
        res: Any,  # noqa: ANN401 (legacy return values are untyped)
    ) -> None:
        data["ppg_features"] = res[0].float().clone()

    def ppg_pairs(
        data: dict[str, Any],
        args: tuple[Any, ...],
        kw: dict[str, Any],
        res: Any,  # noqa: ANN401 (legacy return values are untyped)
    ) -> None:
        data["pairs_ppg"] = res[0].clone()

    def union(
        data: dict[str, Any],
        args: tuple[Any, ...],
        kw: dict[str, Any],
        res: Any,  # noqa: ANN401 (legacy return values are untyped)
    ) -> None:
        data["union_boxes"] = res.bbox.clone()

    def rects(
        data: dict[str, Any],
        args: tuple[Any, ...],
        kw: dict[str, Any],
        res: Any,  # noqa: ANN401 (legacy return values are untyped)
    ) -> None:
        data["rect_head"], data["rect_tail"] = res[0].clone(), res[1].clone()

    def predictor_in(module: nn.Module, args: tuple[Any, ...]) -> None:
        recorder.data["pairs_final"] = args[1][0].clone()
        recorder.data["roi_features"] = args[4].clone()
        recorder.data["union_features"] = args[5].clone()

    def pairwise(data: dict[str, Any], args: tuple[Any, ...], kw: dict[str, Any], res: Any) -> None:  # noqa: ANN401
        data["obj_feats_in"], data["rel_feats_in"] = res[0].clone(), res[1].clone()

    def refine(data: dict[str, Any], args: tuple[Any, ...], kw: dict[str, Any], res: Any) -> None:  # noqa: ANN401
        data["refine_logits"], data["refine_labels"] = res[0].clone(), res[1].clone()

    def gcn_obj(module: nn.Module, args: tuple[Any, ...]) -> None:
        recorder.data["obj_feats_gcn"] = args[0].clone()

    def gcn_rel(module: nn.Module, args: tuple[Any, ...]) -> None:
        recorder.data["rel_feats_gcn"] = args[0].clone()

    recorder.wrap(head.samp_processor, "prepare_test_pairs", pairs_all)
    recorder.wrap(head.semafilter, "sx", pairs_sema)
    def rect_input(module: nn.Module, args: tuple[Any, ...]) -> None:
        recorder.data["rect_head"] = args[0][:, 0].clone()
        recorder.data["rect_tail"] = args[0][:, 1].clone()

    if box == "hbb":
        recorder.wrap(head.PPG_HBB, "calculate_HBB", ppg_features)
        recorder.wrap(head.PPG_HBB, "sx_HBB", ppg_pairs)
        # The horizontal masks are built inline in forward: record the layout encoder's input.
        head.union_feature_extractor.rect_conv.register_forward_pre_hook(rect_input)
    else:
        recorder.wrap(head.PPG, "calculate_spatialOriented", ppg_features)
        recorder.wrap(head.PPG, "sx_Oriented", ppg_pairs)
        recorder.wrap(head.union_feature_extractor, "encoder_box", rects)
    recorder.wrap(feats_module, "boxlist_union", union)
    recorder.wrap(head.predictor.pairwise_feature_extractor, "forward", pairwise)
    recorder.wrap(head.predictor, "refine_obj_labels", refine)
    head.predictor.register_forward_pre_hook(predictor_in)
    head.predictor.post_emb.register_forward_pre_hook(gcn_obj)
    head.predictor.down_samp.register_forward_pre_hook(gcn_rel)


def _run(
    head: Any,  # noqa: ANN401
    roi_head: Any,  # noqa: ANN401
    features: list[torch.Tensor],
    boxes: torch.Tensor,
    labels: torch.Tensor,
    image_size: tuple[int, int],
    mode: str,
    proposal_in: Any = None,  # noqa: ANN401 (legacy BoxList)
    scale: list[float] | None = None,
    box: str = "obb",
) -> dict[str, Any]:
    """Run the legacy relation head the way the legacy detector's ``forward`` does.

    That is ``RotatedTwoStageDetector_Mul.forward`` for oriented boxes and
    ``TwoStageDetector_RS_HBB.forward`` for horizontal ones.

    Args:
        head: Legacy ``ROIRelationHead`` (eval mode).
        roi_head: mmrotate Oriented R-CNN or mmdet (``lib_mmdet``) Faster R-CNN RoI head (the
            ``OBj`` detector).
        features: FPN levels ``(1, C, H_l, W_l)``.
        boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal ground-truth boxes in input pixels.
        labels: ``(N,)`` classes from 1.
        image_size: Padded input ``(W, H)``.
        mode: ``predcls``, ``sgcls`` or ``sgdet``.
        proposal_in: SGDet: the legacy proposals ``batch`` built (boxes in input pixels,
            ``predict_logits``, ``boxes_per_cls``, ``pred_labels``, ``pred_scores``).
        scale: SGDet: the factors from full resolution to input pixels (``[w_f, h_f, hw_f]``
            oriented, ``[w_f, h_f]`` horizontal).
        box: ``obb`` or ``hbb``.

    Returns:
        Recorded intermediate results and outputs.
    """
    from maskrcnn_benchmark.structures.bounding_box import BoxList

    if box == "hbb":
        from mmdet.core import bbox2roi as rbbox2roi
    else:
        from mmrotate.core.bbox.transforms import rbbox2roi

    recorder = Recorder()
    _instrument(head, recorder, box)
    proposal = BoxList(boxes.clone(), image_size, "xyxy" if box == "hbb" else "xywha")
    proposal.add_field("labels", labels.clone())
    with torch.no_grad():
        if mode == "sgcls":
            # The detectors' forward, "Sgcls" branch (the same for both box types).
            cls_score = roi_head._bbox_forward(features, rbbox2roi([boxes]))["cls_score"][:, POS]
            pred_labels = torch.argmax(cls_score[:, 1:], dim=1) + 1
            probs = torch.softmax(cls_score, 1)
            proposal.add_field("predict_logits", cls_score)
            proposal.add_field("pred_labels", pred_labels)
            proposal.add_field("pred_scores", probs[torch.arange(len(probs)), pred_labels])
            recorder.data["det_logits"] = cls_score.clone()
        if mode == "sgdet":
            # The detectors' forward, "Sgdets" branch.
            proposal = proposal_in
            _, result, _ = head(features, [proposal], [proposal], OBj=roi_head, s_f=[scale])
        else:
            _, result, _ = head(features, [proposal], None, OBj=roi_head)
    out = recorder.data
    res = result[0]
    if mode == "sgdet":
        out["result/boxes"] = res.bbox.clone()
    for key in (
        "pred_labels",
        "pred_scores",
        "rel_pair_idxs",
        "pred_rel_scores",
        "pred_rel_labels",
    ):
        out[f"result/{key}"] = res.get_field(key).clone()
    return out


def _tiny_labels(sf_allowed: np.ndarray, count: int, gen: np.random.Generator) -> np.ndarray:
    """Labels from a group of classes that relate to each other, so many pairs pass the filter.

    The group grows greedily from the class allowed with the most classes, adding the class that
    keeps the most pairs (both directions) allowed.

    Args:
        sf_allowed: ``(49, 49)`` allowed class pairs.
        count: Number of objects.
        gen: Random generator.

    Returns:
        ``(count,)`` int64 labels from 1.
    """
    allowed = sf_allowed[1:, 1:]
    group = [int(np.argmax(allowed.sum(0) + allowed.sum(1)))]
    while len(group) < 5:
        score = allowed[group].sum(0) + allowed[:, group].sum(1)
        score[group] = -1
        group.append(int(np.argmax(score)))
    return gen.choice(np.asarray(group) + 1, size=count).astype(np.int64)


def _random_boxes(count: int, width: int, height: int, gen: torch.Generator) -> torch.Tensor:
    """Random le90 boxes inside an image.

    Args:
        count: Number of boxes.
        width: Image width.
        height: Image height.
        gen: Random generator.

    Returns:
        ``(count, 5)`` float32 boxes with ``w >= h``.
    """
    rand = torch.rand(count, 5, generator=gen)
    w = 8 + rand[:, 2] * 72
    h = 4 + rand[:, 3] * (w - 4)
    cx = w / 2 + rand[:, 0] * (width - w)
    cy = w / 2 + rand[:, 1] * (height - w)
    angle = (rand[:, 4] - 0.5) * torch.pi * 0.999
    return torch.stack((cx, cy, w, h, angle), dim=1)


@app.command(help="Dump tiny random-weight relation head fixtures (small, committed).")
def components(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "relation_parity_v1.pt"
    ),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump the tiny component fixture: PredCls and SGCls, PPG and semantic filter active.

    Args:
        output: Output file.
        seed: Random seed.
    """
    tools = _detector_tools()
    _, _, build_head = tools._builders()
    tiny = {"pooling": 32, "hidden": 8, "embed": 10, "mlp": 16, "word": 12}
    max_pairs = 60
    subs = {
        "self.mlp_dim = 2048": f"self.mlp_dim = {tiny['mlp']}",
        "self.embed_dim = 300": f"self.embed_dim = {tiny['word']}",
    }
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    np_gen = np.random.default_rng(seed)
    sf = np.asarray(json.loads((REL_DIR / "SF_list.json").read_text()))
    allowed = sf.sum(-1) > 0

    roi_cfg = dict(tools.ROI)
    roi_cfg["bbox_head"] = dict(
        roi_cfg["bbox_head"], num_classes=48, fc_out_channels=tiny["pooling"]
    )
    roi_head = build_head(roi_cfg)
    tools._randomise(roi_head, gen)
    width_px, height_px = 256, 192
    # float16-representable values, so the stored features are exact.
    features = [
        torch.randn(1, 16, height_px // s, width_px // s, generator=gen).half().float()
        for s in (4, 8, 16, 32, 64)
    ]
    boxes = _random_boxes(16, width_px, height_px, gen)
    labels = torch.from_numpy(_tiny_labels(allowed, 16, np_gen))

    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/tiny": torch.tensor([tiny[k] for k in ("pooling", "hidden", "embed", "mlp", "word")]),
        "meta/max_pairs": max_pairs,
        "meta/image_size": torch.tensor([width_px, height_px]),
        "roi_head": tools._half_state(roi_head),
        "features": [f.half() for f in features],
        "boxes": boxes,
        "labels": labels,
        "sf_allowed": torch.from_numpy(allowed),
    }
    for mode, steps in (("predcls", 4), ("sgcls", 3)):
        head_class, cfg = _setup_legacy(
            _overrides(mode, tiny["pooling"], steps, tiny), subs, max_pairs
        )
        head = head_class(cfg, 16)
        tools._randomise(head, gen)
        with torch.no_grad():
            for sub in head.modules():
                if isinstance(sub, nn.BatchNorm1d | nn.BatchNorm2d):
                    # float16-representable, like the parameters, so the stored state is exact.
                    running_mean, running_var = sub.running_mean, sub.running_var
                    assert running_mean is not None and running_var is not None
                    mean = torch.randn(running_mean.shape, generator=gen) * 0.1
                    var = 0.5 + torch.rand(running_var.shape, generator=gen)
                    running_mean.copy_(mean.half().float())
                    running_var.copy_(var.half().float())
        head.eval()
        state = tools._half_state(head)
        out[f"{mode}/state"] = {k: v for k, v in state.items() if not k.startswith(("PPG_HBB.",))}
        out[f"{mode}/steps"] = steps
        out[f"{mode}/logit_scale"] = head.predictor.logit_scale.detach().clone()
        record = _run(head, roi_head, features, boxes, labels, (width_px, height_px), mode)
        for key, value in record.items():
            # Layout masks are binary.
            out[f"{mode}/{key}"] = value.to(torch.uint8) if key.startswith("rect_") else value
        typer.echo(
            f"{mode}: {len(record['pairs_all'])} pairs -> {len(record['pairs_sema'])} after the "
            f"semantic filter -> {len(record['pairs_final'])} kept"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB)")


def _per_class(
    boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Detections as the legacy ``simple_test`` returns them: one array per class.

    Args:
        boxes: ``(N, 5)`` le90 boxes.
        scores: ``(N,)`` scores.
        labels: ``(N,)`` classes from 1.
        logits: ``(N, 49)`` class logits, background first.

    Returns:
        ``(results, class logits, boxes per class)`` per class ``0 .. 47``: ``(n, 6)`` boxes
        with scores, ``(n, 49)`` logits with the background last, ``(n, 49, 5)`` boxes;
        each class sorted by decreasing score, like the legacy NMS output.
    """
    results, cls_scores, per_cls = [], [], []
    background_last = [*range(1, 49), 0]
    for cls in range(48):
        index = (labels == cls + 1).nonzero().squeeze(1)
        index = index[scores[index].argsort(descending=True)]
        dets = torch.cat((boxes[index], scores[index, None]), dim=1)
        results.append(dets.numpy().astype(np.float32).reshape(-1, 6))
        cls_scores.append(logits[index][:, background_last].numpy().astype(np.float32))
        per_cls.append(boxes[index, None].expand(-1, 49, 5).numpy().astype(np.float32))
    return results, cls_scores, per_cls


def _legacy_select(
    batch: Callable[..., Any],
    detections: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    gt: tuple[torch.Tensor, torch.Tensor],
    full_size: tuple[int, int],
    scale: float,
) -> tuple[Any, list[float]]:
    """Run the legacy ``RotatedTwoStageDetector_Mul.batch`` on given detections.

    Args:
        batch: The legacy method.
        detections: ``(boxes, scores, labels from 1, logits background first)``.
        gt: ``(boxes, labels)`` ground truth at full resolution.
        full_size: Full-resolution ``(W, H)``.
        scale: Factor from full resolution to the network input (both axes).

    Returns:
        ``(proposals, [w_f, h_f, hw_f])`` as the legacy method returns them.
    """
    from types import SimpleNamespace

    from maskrcnn_benchmark.structures.bounding_box import BoxList

    per_class = _per_class(*detections)
    gt_boxes, gt_labels = gt
    width, height = full_size
    factor = torch.tensor([scale, scale, scale, scale, 1.0], dtype=torch.float32)
    target = BoxList(gt_boxes.clone(), (width, height), "xywha")
    target.add_field("labels", gt_labels.clone())
    target.add_field("target1", BoxList(gt_boxes * factor, (width, height), "xywha"))
    target.add_field("data", {"img_metas": [SimpleNamespace(data={})]})
    pad = (int(height * scale), int(width * scale), 3)
    target.add_field("data1", {"img_metas": [SimpleNamespace(data={"pad_shape": pad})]})
    target.add_field("relation", torch.zeros(0))
    relation_cfg = SimpleNamespace(PREDICTOR="RPCM")
    fake = SimpleNamespace(
        training=False,
        simple_test=lambda img, metas: ([per_class[0]], per_class[1], per_class[2]),
        ori_cfg=SimpleNamespace(MODEL=SimpleNamespace(ROI_RELATION_HEAD=relation_cfg)),
    )
    image = torch.zeros(1, 3, height, width)
    proposals, factors = batch(fake, image, [target])
    return proposals, factors


def _clustered_boxes(
    count: int, clusters: int, width: int, height: int, gen: torch.Generator
) -> torch.Tensor:
    """Random le90 boxes in a few tight clusters, so that many pairs overlap.

    Args:
        count: Boxes.
        clusters: Cluster centres.
        width: Image width.
        height: Image height.
        gen: Random generator.

    Returns:
        ``(count, 5)`` float32 boxes.
    """
    base = _random_boxes(clusters, width, height, gen)
    pick = torch.randint(0, clusters, (count,), generator=gen)
    boxes = base[pick].clone()
    boxes[:, :2] += torch.randn(count, 2, generator=gen) * boxes[:, 2:4].min(1)[0][:, None] * 0.1
    boxes[:, 2:4] *= 1 + 0.1 * torch.randn(count, 2, generator=gen)
    boxes[:, 4] += 0.05 * torch.randn(count, generator=gen)
    return boxes.half().float()


@app.command("sgdet-components", help="Dump tiny SGDet fixtures (small, committed).")
def sgdet_components(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "sgdet_parity_v1.pt"
    ),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump the SGDet fixture: detection selection, the two class NMS, and a tiny head.

    Everything runs through the genuine legacy code: ``RotatedTwoStageDetector_Mul.batch``
    with a stand-in ``simple_test`` returning given detections, ``obj_prediction_nms``,
    ``RPCM.nms_per_cls``, and ``ROIRelationHead`` in SGDet mode.

    Args:
        output: Output file.
        seed: Random seed.
    """
    from types import SimpleNamespace

    tools = _detector_tools()
    _, _, build_head = tools._builders()
    tiny = {"pooling": 32, "hidden": 8, "embed": 10, "mlp": 16, "word": 12}
    subs = {
        "self.mlp_dim = 2048": f"self.mlp_dim = {tiny['mlp']}",
        "self.embed_dim = 300": f"self.embed_dim = {tiny['word']}",
    }
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    head_class, cfg = _setup_legacy(_overrides("sgdet", tiny["pooling"], 3, tiny), subs, None)
    batch = tools._legacy_hodnet_class().batch
    utils = importlib.import_module(f"{REL}.utils_relation")
    rpcm_class = sys.modules[f"{REL}.roi_relation_predictors"].RPCM
    out: dict[str, Any] = {"meta/fixture_version": FIXTURE_VERSION}

    # 1. Detection selection: score cascade, class-major order, zero-coordinate quirk.
    full_w, full_h, scale = 768, 576, 1 / 3

    def case(scores: list[float], labels: list[int], zero: dict[int, int] | None = None) -> None:
        n = len(scores)
        boxes = _random_boxes(n, full_w, full_h, gen).half().float()
        for row, column in (zero or {}).items():
            boxes[row, column] = 0.0
        det = (
            boxes,
            torch.tensor(scores, dtype=torch.float32),
            torch.tensor(labels),
            torch.randn(n, 49, generator=gen).half().float(),
        )
        gt_boxes = torch.cat((boxes[: n // 2] * 1.02, _random_boxes(3, full_w, full_h, gen)))
        gt = (gt_boxes.half().float(), torch.randint(1, 49, (len(gt_boxes),), generator=gen))
        proposals, factors = _legacy_select(batch, det, gt, (full_w, full_h), scale)
        key = f"select/{len([k for k in out if k.endswith('/in_boxes')])}"
        out[f"{key}/in_boxes"], out[f"{key}/in_scores"] = det[0], det[1]
        out[f"{key}/in_labels"], out[f"{key}/in_logits"] = det[2], det[3]
        out[f"{key}/gt_boxes"], out[f"{key}/gt_labels"] = gt
        out[f"{key}/boxes"] = proposals.get_field("boxes_per_cls")[:, 0].clone()
        out[f"{key}/bbox"] = proposals.bbox.clone()
        for field in ("predict_logits", "pred_labels", "pred_scores", "labels"):
            out[f"{key}/{field}"] = proposals.get_field(field).clone()
        out[f"{key}/factors"] = torch.tensor(factors, dtype=torch.float64)

    case([0.9, 0.35, 0.8, 0.5, 0.1, 0.02], [3, 7, 3, 12, 7, 20])
    case([0.9, 0.5, 0.15, 0.05], [5, 5, 9, 2])  # second class only from 0.1
    case([0.8, 0.0002, 0.25], [11, 11, 11])  # one class at every threshold
    case([0.9, 0.7, 0.6, 0.4, 0.3], [1, 2, 2, 4, 4], zero={1: 2, 3: 3})  # w = 0, h = 0
    case([0.9, 0.7, 0.6, 0.4], [1, 2, 3, 4], zero={2: 1, 0: 3})  # cy = 0, h = 0

    # 2. The two greedy class NMS on clustered boxes.
    for index, (count, clusters) in enumerate(((12, 3), (40, 6), (25, 25))):
        boxes = _clustered_boxes(count, clusters, full_w, full_h, gen)
        logits = (torch.randn(count, 49, generator=gen) * 2).half().float()
        per_cls = boxes[:, None].expand(count, 49, 5).contiguous()
        post = utils.obj_prediction_nms(per_cls, logits, 0.5, flag=True)
        fake = SimpleNamespace(type="Large_RS_OBB", nms_thresh=0.5)
        decoder = rpcm_class.nms_per_cls(fake, logits, [per_cls], [count])
        out[f"nms/{index}/boxes"], out[f"nms/{index}/logits"] = boxes, logits
        out[f"nms/{index}/post"], out[f"nms/{index}/decoder"] = post.clone(), decoder.clone()

    # 3. A tiny relation head in SGDet mode, fed by the legacy selection.
    roi_cfg = dict(tools.ROI)
    roi_cfg["bbox_head"] = dict(
        roi_cfg["bbox_head"], num_classes=48, fc_out_channels=tiny["pooling"]
    )
    roi_head = build_head(roi_cfg)
    tools._randomise(roi_head, gen)
    width_px, height_px = 256, 192
    features = [
        torch.randn(1, 16, height_px // s, width_px // s, generator=gen).half().float()
        for s in (4, 8, 16, 32, 64)
    ]
    count = 20
    boxes = _clustered_boxes(count, 8, full_w, full_h, gen)
    det = (
        boxes,
        torch.rand(count, generator=gen).half().float(),
        torch.randint(1, 7, (count,), generator=gen),
        (torch.randn(count, 49, generator=gen) * 2).half().float(),
    )
    gt = (boxes[:5].clone(), torch.randint(1, 49, (5,), generator=gen))
    proposals, factors = _legacy_select(batch, det, gt, (full_w, full_h), scale)
    head = head_class(cfg, 16)
    tools._randomise(head, gen)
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
    # Round the weights to float16-representable values before the run, as stored.
    state = tools._half_state(head)
    roi_state = tools._half_state(roi_head)
    record = _run(
        head,
        roi_head,
        features,
        proposals.bbox,
        proposals.get_field("labels"),
        (width_px, height_px),
        "sgdet",
        proposal_in=proposals,
        scale=factors,
    )
    out["head/state"] = {k: v for k, v in state.items() if not k.startswith("PPG_HBB.")}
    out["head/tiny"] = torch.tensor([tiny[k] for k in ("pooling", "hidden", "embed", "mlp", "word")])
    out["head/roi_head"] = roi_state
    out["head/features"] = [f.half() for f in features]
    out["head/image_size"] = torch.tensor([width_px, height_px])
    out["head/det_boxes"], out["head/det_scores"] = det[0], det[1]
    out["head/det_labels"], out["head/det_logits"] = det[2], det[3]
    out["head/factors"] = torch.tensor(factors, dtype=torch.float64)
    out["head/bbox"] = proposals.bbox.clone()
    for key, value in record.items():
        out[f"head/{key}"] = value.to(torch.uint8) if key.startswith("rect_") else value
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): head on {len(proposals)} of "
        f"{count} detections, {len(record['pairs_final'])} pairs"
    )


@app.command(help="Dump cv2.fillPoly masks of random polygons (small, committed).")
def raster(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "raster_parity_v1.pt"
    ),
    count: Annotated[int, typer.Option(help="Number of random rotated boxes.")] = 4000,
    size: Annotated[int, typer.Option(help="Canvas side (the relation head uses 27).")] = 27,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump polygons and their ``cv2.fillPoly`` masks, bit-packed.

    Boxes are centred in and around the canvas (a third cross its border) and their corners are
    rounded away from the centre, as ``RelationFeatureExtractor.encoder_box`` does.

    Args:
        output: Output file.
        count: Number of random boxes.
        size: Canvas side.
        seed: Random seed.
    """
    import cv2

    gen = np.random.default_rng(seed)
    polys = []
    for _ in range(count):
        cx, cy = gen.uniform(-0.5 * size, 1.5 * size, 2)
        w = gen.uniform(0.2, 1.5 * size)
        h = gen.uniform(0.05, w)
        a = gen.uniform(-np.pi / 2, np.pi / 2)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ rot.T + [cx, cy]
        x = np.where(pts[:, 0] <= cx, np.floor(pts[:, 0]), np.ceil(pts[:, 0]))
        y = np.where(pts[:, 1] <= cy, np.floor(pts[:, 1]), np.ceil(pts[:, 1]))
        polys.append(np.stack([x, y], 1).astype(np.int64))
    edge_cases = [
        [[0, 0], [0, 0], [0, 0], [0, 0]],  # a single point
        [[5, 5], [20, 5], [12, 5], [3, 5]],  # flat
        [[-50, -50], [80, -50], [80, 80], [-50, 80]],  # covers the canvas
        [[2, 2], [24, 2], [13, 13], [24, 24]],  # concave
        [[30, 1], [40, 1], [40, 9], [30, 9]],  # right of the canvas
        [[-1, 21], [2, 36], [-3, 37], [-6, 22]],  # clipped edges keep their rows
        [[13, -30], [14, 60], [12, 60], [13, -30]],  # thin spike through the canvas
        [[0, 26], [26, 0], [26, 26], [0, 0]],  # self-crossing
    ]
    polys += [np.asarray(p, dtype=np.int64) for p in edge_cases]
    masks = np.stack([cv2.fillPoly(np.zeros((size, size), np.uint8), [p], 1) for p in polys])
    out = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/opencv": cv2.__version__,
        "meta/size": size,
        "polys": torch.from_numpy(np.stack(polys)),
        "masks_packed": torch.from_numpy(np.packbits(masks.astype(bool), axis=None)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): {len(polys)} polygons")


@app.command(help="Dump cv2.resize INTER_LINEAR outputs of random uint8 images (committed).")
def resize(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "resize_parity_v1.pt"
    ),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump random RGB images and their ``cv2.resize`` outputs.

    Args:
        output: Output file.
        seed: Random seed.
    """
    import cv2

    gen = np.random.default_rng(seed)
    # (height, width) -> (height, width): shrinking like a STAR image to 1024, odd ratios, and
    # enlarging (rare on STAR).
    cases = [((97, 131), (30, 41)), ((170, 161), (51, 49)), ((64, 80), (93, 117))]
    out: dict[str, Any] = {"meta/fixture_version": FIXTURE_VERSION, "meta/opencv": cv2.__version__}
    for i, ((h, w), (oh, ow)) in enumerate(cases):
        image = gen.integers(0, 256, (h, w, 3), dtype=np.uint8)
        resized = cv2.resize(image, (ow, oh), interpolation=cv2.INTER_LINEAR)
        out[f"{i}/image"] = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        out[f"{i}/resized"] = torch.from_numpy(resized).permute(2, 0, 1).contiguous()
    out["meta/cases"] = len(cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): {len(cases)} cases")


def _read_ground_truth(cache: Path, image_name: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Read one image's polygons and labels from the eosgg annotation cache.

    Args:
        cache: eosgg HDF5 annotation cache.
        image_name: Image file name, e.g. ``0701.png``.

    Returns:
        ``(polygons (N, 8), labels (N,), relative file name)``.
    """
    import h5py

    with h5py.File(cache, "r") as h5:
        names = [n.decode() for n in h5["images/file_name"][()]]
        index = next(i for i, n in enumerate(names) if n.endswith("/" + image_name))
        start = int(h5["images/obj_start"][index])
        count = int(h5["images/obj_count"][index])
        polygons = h5["objects/polygon"][start : start + count]
        labels = h5["objects/label"][start : start + count]
    return polygons, labels, names[index]


@app.command(help="Run the real RPCM relation head on a whole STAR test image.")
def checkpoint(
    detector: Annotated[Path, typer.Argument(exists=True, help="OBB_swin_L_OBD.pth")],
    relation: Annotated[Path, typer.Argument(exists=True, help="LOBB_RPCM_<mode>.pth")],
    dataset: Annotated[Path, typer.Argument(exists=True, help="Folder holding STAR-object/.")],
    cache: Annotated[Path, typer.Argument(exists=True, help="eosgg annotation cache (.h5).")],
    mode: Annotated[str, typer.Option(help="predcls or sgcls.")] = "predcls",
    image: Annotated[str, typer.Option(help="Test image file name.")] = "0701.png",
    output: Annotated[Path | None, typer.Option(help="Fixture file to write.")] = None,
) -> None:
    """Dump the real-weight fixture.

    Args:
        detector: HOD-Net checkpoint (branch 0 gives the features and the ``OBj`` RoI head).
        relation: RPCM checkpoint of the mode.
        dataset: STAR root.
        cache: Annotation cache.
        mode: Task.
        image: Image file name.
        output: Output file (default ``data/processed/rpcm_<mode>_parity_v1.pt``).
    """
    tools = _detector_tools()
    build_backbone, build_neck, build_head = tools._builders()
    import mmcv
    from mmrotate.core.bbox.transforms import poly2obb_np

    output = output or REPO_ROOT / "data" / "processed" / f"rpcm_{mode}_parity_v1.pt"
    polygons, labels, file_name = _read_ground_truth(cache, image)
    # The legacy DOTA loader: poly2obb_np(le90) per polygon, dropping boxes it rejects.
    obbs, keep = [], []
    for i, poly in enumerate(polygons):
        obb = poly2obb_np(np.asarray(poly, dtype=np.float32), "le90")
        if obb is not None:
            obbs.append(obb)
            keep.append(i)
    gt = np.asarray(obbs, dtype=np.float32)
    labels = labels[keep]

    # The legacy test pipeline (STAR_obb_predcls_sgcls.py, data.test): MultiScaleFlipAug at
    # (1024, 1024) without flipping, then RResize (keep ratio), Normalize and Pad to 32.
    from mmdet.datasets.pipelines import Normalize, Pad
    from mmrotate.datasets.pipelines.transforms import RResize

    img = mmcv.imread(str(dataset / file_name))
    results: dict[str, Any] = {
        "img": img,
        "img_shape": img.shape,
        "ori_shape": img.shape,
        "img_fields": ["img"],
        "gt_bboxes": gt.copy(),
        "gt_labels": labels.copy(),
        "bbox_fields": ["gt_bboxes"],
        "scale": (1024, 1024),
        "flip": False,
        "flip_direction": None,
    }
    for transform in (
        RResize(),
        Normalize(mean=tools.MEAN, std=tools.STD, to_rgb=True),
        Pad(size_divisor=32),
    ):
        results = transform(results)
    tensor = torch.from_numpy(results["img"].copy()).permute(2, 0, 1)[None].float()
    boxes = torch.from_numpy(results["gt_bboxes"]).float()
    meta = results
    height, width = tensor.shape[-2:]

    cfg_path = LEGACY / "configs" / "RSOBB" / "STAR_obb_sgdet.py"
    namespace: dict[str, Any] = {}
    exec(compile(cfg_path.read_text(), str(cfg_path), "exec"), namespace)
    model_cfg = namespace["model"]
    parts = {
        "backbone": build_backbone(dict(model_cfg["backbone"], init_cfg=None)),
        "neck": build_neck(model_cfg["neck"]),
        "roi_head": build_head(dict(model_cfg["roi_head"], test_cfg=model_cfg["test_cfg"]["rcnn"])),
    }
    det_state = torch.load(detector, map_location="cpu")["state_dict"]
    for name, module in parts.items():
        sub = {k[len(name) + 1 :]: v for k, v in det_state.items() if k.startswith(name + ".")}
        module.load_state_dict(sub, strict=True)
    del det_state

    steps = 4 if mode == "predcls" else 3
    head_class, cfg = _setup_legacy(_overrides(mode, 4096, steps, None), {}, None)
    head = head_class(cfg, 256)
    rel_state = torch.load(relation, map_location="cpu")["state_dict"]
    prefix = "roi_heads.relation."
    sub = {k[len(prefix) :]: v for k, v in rel_state.items() if k.startswith(prefix)}
    missing, unexpected = head.load_state_dict(sub, strict=False)
    missing_roots = sorted({k.split(".")[0] for k in missing})
    unexpected_roots = sorted({".".join(k.split(".")[:2]) for k in unexpected})
    typer.echo(f"relation head: missing {missing_roots}, unexpected {unexpected_roots}")
    head.eval()

    with torch.no_grad():
        features = parts["neck"](parts["backbone"](tensor))
    record = _run(
        head,
        parts["roi_head"],
        list(features),
        boxes,
        torch.from_numpy(labels),
        (width, height),
        mode,
    )
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/image": file_name,
        "meta/mode": mode,
        "meta/steps": steps,
        "meta/scale_factor": torch.tensor(np.asarray(meta["scale_factor"], dtype=np.float64)),
        "meta/img_shape": torch.tensor(meta["img_shape"][:2]),
        "meta/ori_shape": torch.tensor(meta["ori_shape"][:2]),
        "input": tensor,
        "gt_obb": torch.from_numpy(gt),
        "gt_keep": torch.tensor(keep),
        "boxes": boxes,
        "labels": torch.from_numpy(labels),
    }
    # Local file: keep everything whole except the (pairs, 4096) feature matrices, which are
    # sampled plus their first rows. Layout masks are binary.
    big = {"union_features", "rel_feats_in", "rel_feats_gcn"}
    for key, value in record.items():
        if key in big:
            tools._store(out, key, value, limit=0, samples=8192)
            out[f"{key}/rows"] = value[:64].clone()
        else:
            out[key] = value.to(torch.uint8) if key.startswith("rect_") else value
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): {len(boxes)} objects, "
        f"{len(record['pairs_all'])} pairs -> {len(record['pairs_sema'])} -> "
        f"{len(record['pairs_final'])}"
    )


@app.command("sgdet-checkpoint", help="Run the real RPCM SGDet model on a whole STAR test image.")
def sgdet_checkpoint(
    relation: Annotated[Path, typer.Argument(exists=True, help="LOBB_RPCM_SGDet.pth")],
    dataset: Annotated[Path, typer.Argument(exists=True, help="Folder holding STAR-object/.")],
    cache: Annotated[Path, typer.Argument(exists=True, help="eosgg annotation cache (.h5).")],
    image: Annotated[str, typer.Option(help="Test image file name.")] = "0701.png",
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "data" / "processed" / "rpcm_sgdet_parity_v1.pt"
    ),
) -> None:
    """Dump the real-weight SGDet fixture (CPU: several minutes).

    Runs ``RotatedTwoStageDetector_Mul.batch`` (HOD-Net ``simple_test`` on the full image
    padded to 32, then the legacy detection selection) and the relation head on the
    1024-pixel input, all with the checkpoint's own weights.

    Args:
        relation: RPCM SGDet checkpoint (holds HOD-Net and the relation head).
        dataset: STAR root.
        cache: Annotation cache.
        image: Image file name.
        output: Output file.
    """
    from types import SimpleNamespace

    tools = _detector_tools()
    build_backbone, build_neck, build_head = tools._builders()
    head_class, cfg = _setup_legacy(_overrides("sgdet", 4096, 3, None), {}, None)
    detector_cls = tools._legacy_hodnet_class()
    # The pipelines import mmrotate, which needs the legacy stubs registered above.
    import mmcv
    from mmdet.datasets.pipelines import Normalize, Pad
    from mmrotate.core.bbox.transforms import poly2obb_np
    from mmrotate.datasets.pipelines.transforms import RResize

    from maskrcnn_benchmark.structures.bounding_box import BoxList

    polygons, labels, file_name = _read_ground_truth(cache, image)
    obbs, keep = [], []
    for i, poly in enumerate(polygons):
        obb = poly2obb_np(np.asarray(poly, dtype=np.float32), "le90")
        if obb is not None:
            obbs.append(obb)
            keep.append(i)
    gt = np.asarray(obbs, dtype=np.float32)
    labels = labels[keep]
    img = mmcv.imread(str(dataset / file_name))

    def pipeline(resize: bool) -> dict[str, Any]:
        """The legacy SGDet test pipelines: full resolution, or SGDT_test (1024).

        Args:
            resize: Apply ``RResize`` to 1024 first.

        Returns:
            The transformed results.
        """
        results: dict[str, Any] = {
            "img": img.copy(),
            "img_shape": img.shape,
            "ori_shape": img.shape,
            "img_fields": ["img"],
            "gt_bboxes": gt.copy(),
            "gt_labels": labels.copy(),
            "bbox_fields": ["gt_bboxes"],
            "scale": (1024, 1024),
            "flip": False,
            "flip_direction": None,
        }
        steps = [Normalize(mean=tools.MEAN, std=tools.STD, to_rgb=True), Pad(size_divisor=32)]
        for transform in ([RResize()] if resize else []) + steps:
            results = transform(results)
        return results

    full, small = pipeline(False), pipeline(True)
    full_tensor = torch.from_numpy(full["img"].copy()).permute(2, 0, 1)[None].float()
    small_tensor = torch.from_numpy(small["img"].copy()).permute(2, 0, 1)[None].float()
    small_h, small_w = small_tensor.shape[-2:]

    cfg_path = LEGACY / "configs" / "RSOBB" / "STAR_obb_sgdet.py"
    namespace: dict[str, Any] = {}
    exec(compile(cfg_path.read_text(), str(cfg_path), "exec"), namespace)
    model_cfg = namespace["model"]
    state = torch.load(relation, map_location="cpu")["state_dict"]

    def load(module: nn.Module, prefix: str) -> nn.Module:
        """Load the checkpoint entries under a prefix into a module.

        Args:
            module: Module to fill.
            prefix: Component prefix, e.g. ``"backbone_d2."``.

        Returns:
            The module in eval mode.
        """
        sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        module.load_state_dict(sub)
        module.eval()  # not chained: mmdet's Swin ``train()`` returns None
        return module

    branches = []
    for suffix in ("", "_d2"):
        backbone = load(
            build_backbone(dict(model_cfg["backbone"], init_cfg=None)), f"backbone{suffix}."
        )
        neck = load(build_neck(model_cfg["neck"]), f"neck{suffix}.")
        rpn = load(
            build_head(dict(model_cfg["rpn_head"], test_cfg=model_cfg["test_cfg"]["rpn"])),
            f"rpn_head{suffix}.",
        )
        roi = load(
            build_head(dict(model_cfg["roi_head"], test_cfg=model_cfg["test_cfg"]["rcnn"])),
            f"roi_head{suffix}.",
        )
        branches.append((backbone, neck, rpn, roi))
    detector = detector_cls.__new__(detector_cls)
    nn.Module.__init__(detector)
    detector.all_extract_feat = [nn.Sequential(b, n) for b, n, _, _ in branches]
    detector.all_RPN = [rpn for _, _, rpn, _ in branches]
    detector.all_ROI = [roi for _, _, _, roi in branches]
    detector.training = False
    relation_cfg = SimpleNamespace(PREDICTOR="RPCM")
    detector.ori_cfg = SimpleNamespace(MODEL=SimpleNamespace(ROI_RELATION_HEAD=relation_cfg))

    height, width = img.shape[:2]
    target = BoxList(torch.from_numpy(gt), (width, height), "xywha")
    target.add_field("labels", torch.from_numpy(labels))
    target.add_field(
        "target1", BoxList(torch.from_numpy(small["gt_bboxes"]), (small_w, small_h), "xywha")
    )
    target.add_field("data", {"img_metas": [SimpleNamespace(data={})]})
    pad_shape = small["pad_shape"]
    target.add_field("data1", {"img_metas": [SimpleNamespace(data={"pad_shape": pad_shape})]})
    target.add_field("relation", torch.zeros(0))
    with torch.no_grad():
        proposals, factors = detector.batch(full_tensor, [target])
        features = detector.all_extract_feat[0](small_tensor)

    head = head_class(cfg, 256)
    prefix = "roi_heads.relation."
    sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    head.load_state_dict(sub, strict=False)
    head.eval()
    del state
    record = _run(
        head,
        detector.all_ROI[0],
        list(features),
        proposals.bbox,
        proposals.get_field("labels"),
        (small_w, small_h),
        "sgdet",
        proposal_in=proposals,
        scale=factors,
    )
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/image": file_name,
        "meta/full_shape": torch.tensor(full["pad_shape"][:2]),
        "input": small_tensor,
        "det_boxes": proposals.get_field("boxes_per_cls")[:, 0].clone(),
        "det_logits": proposals.get_field("predict_logits").clone(),
        "bbox": proposals.bbox.clone(),
        "factors": torch.tensor(factors, dtype=torch.float64),
    }
    big = {"union_features", "rel_feats_in", "rel_feats_gcn"}
    for key, value in record.items():
        if key in big:
            tools._store(out, key, value, limit=0, samples=8192)
            out[f"{key}/rows"] = value[:64].clone()
        else:
            out[key] = value.to(torch.uint8) if key.startswith("rect_") else value
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): {len(proposals)} detections, "
        f"{len(record['pairs_final'])} pairs"
    )

if __name__ == "__main__":
    app()
