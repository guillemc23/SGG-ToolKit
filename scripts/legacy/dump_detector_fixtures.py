r"""Dump mmdet / mmrotate Oriented R-CNN reference outputs for the eosgg detector tests.

Like ``dump_mmcv_fixtures.py``, this runs only in the legacy environment
(``scripts/legacy/setup_env.sh``) and is the only kind of file allowed to import OpenMMLab
packages. The vendored ``legacy/mmdetection_RS`` and ``legacy/mmrote_RS`` sources are used
as-is; they import a few ``maskrcnn_benchmark`` detector classes at module level, which are
replaced by empty stubs (those detectors are not needed here).

Two commands:

- ``components`` builds tiny, randomly initialised versions of every detector part (Swin, FPN,
  oriented RPN head, oriented RoI head) with the exact HOD-Net configuration apart from the
  sizes, and stores their weights, inputs and outputs. The file is small enough to commit.
- ``checkpoint`` runs one branch of the real HOD-Net checkpoint on an image crop and stores
  proposals, detections and feature summaries, for local tests that need the 4 GB weights.

Usage::

    PYTHONPATH=legacy/mmdetection_RS:legacy/mmrote_RS \\
        .venv-legacy/bin/python scripts/legacy/dump_detector_fixtures.py components
"""

import io
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any

import numpy as np
import torch
import typer

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_VERSION = 1
MEAN = [123.675, 116.28, 103.53]
STD = [58.395, 57.12, 57.375]

app = typer.Typer(add_completion=False, rich_markup_mode=None, no_args_is_help=True)


def _stub_maskrcnn_benchmark() -> None:
    """Register empty modules for vendored imports that the detector components never use."""
    names = {
        "maskrcnn_benchmark.modeling.detector.two_stage_RS_HBB": ["TwoStageDetector_RS_HBB"],
        "maskrcnn_benchmark.modeling.detector.roted_RS": ["RotatedDetector_large"],
        "maskrcnn_benchmark.modeling.detector.two_stage_RS_multi_12": [
            "RotatedTwoStageDetector_Mul"
        ],
        # mmrotate.apis needs mmdet dataset helpers the vendored mmdet no longer has.
        "mmrotate.apis": ["inference_detector_by_patches"],
    }
    for parent in (
        "maskrcnn_benchmark",
        "maskrcnn_benchmark.modeling",
        "maskrcnn_benchmark.modeling.detector",
    ):
        sys.modules.setdefault(parent, ModuleType(parent))
    for module_name, classes in names.items():
        module = ModuleType(module_name)
        for cls in classes:
            setattr(module, cls, type(cls, (), {}))
        sys.modules[module_name] = module


# The built mmdet / mmrotate modules are untyped (their attributes are read dynamically).
Builder = Callable[[dict[str, Any]], Any]


def _builders() -> tuple[Builder, Builder, Builder]:
    """Import the mmrotate builders after stubbing.

    Returns:
        ``(build_backbone, build_neck, build_head)``.
    """
    _stub_maskrcnn_benchmark()
    from mmcv import ConfigDict
    from mmrotate.models import build_backbone, build_head, build_neck

    def wrap(build: Callable[[Any], Any]) -> Builder:
        """Make a builder accept plain dicts (heads read their test config by attribute).

        Args:
            build: mmrotate builder.

        Returns:
            Builder that converts its config to ``ConfigDict`` and returns an eval module.
        """
        return lambda cfg: _eval(build(ConfigDict(cfg)))

    return wrap(build_backbone), wrap(build_neck), wrap(build_head)


def _eval(module: torch.nn.Module) -> torch.nn.Module:
    """Switch a module to eval mode and return it.

    mmdet's Swin overrides ``train()`` without returning ``self``, so ``build(...).eval()``
    gives ``None`` for it.

    Args:
        module: Module to switch.

    Returns:
        The same module.
    """
    module.eval()
    return module


def _randomise(module: torch.nn.Module, gen: torch.Generator, scale: float = 0.1) -> None:
    """Randomise the parameters that start constant, so every weight matters in the tests.

    Weights keep their (seeded) default initialisation. Biases, position-bias tables and norm
    affines start as constants and would hide transposed or misplaced weights; they get
    noise (norm scales around 1).

    Args:
        module: Module to modify in place.
        gen: Random generator.
        scale: Standard deviation of the noise.
    """
    norms = (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm2d)
    with torch.no_grad():
        for sub in module.modules():
            for name, param in sub.named_parameters(recurse=False):
                if param.numel() > 1 and not bool((param == param.flatten()[0]).all()):
                    continue
                noise = torch.randn(param.shape, generator=gen) * scale
                is_scale = isinstance(sub, norms) and name == "weight"
                param.copy_(1.0 + noise if is_scale else noise)


SWIN = {
    "type": "SwinTransformer",
    "pretrain_img_size": 224,
    "embed_dims": 8,
    "depths": [2, 2, 2, 2],
    "num_heads": [1, 2, 4, 8],
    "window_size": 7,
    "patch_size": 4,
    "mlp_ratio": 4,
    "qkv_bias": True,
    "qk_scale": None,
    "drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.0,
    "patch_norm": True,
    "out_indices": (0, 1, 2, 3),
    "with_cp": False,
    "convert_weights": False,
}
FPN = {"type": "FPN", "in_channels": [8, 16, 32, 64], "out_channels": 16, "num_outs": 5}
RPN = {
    "type": "OrientedRPNHead",
    "in_channels": 16,
    "feat_channels": 16,
    "version": "le90",
    "anchor_generator": {
        "type": "AnchorGenerator",
        "scales": [8],
        "ratios": [0.5, 1.0, 2.0],
        "strides": [4, 8, 16, 32, 64],
    },
    "bbox_coder": {
        "type": "MidpointOffsetCoder",
        "angle_range": "le90",
        "target_means": [0.0] * 6,
        "target_stds": [1.0, 1.0, 1.0, 1.0, 0.5, 0.5],
    },
    "loss_cls": {"type": "CrossEntropyLoss", "use_sigmoid": True, "loss_weight": 1.0},
    "loss_bbox": {"type": "SmoothL1Loss", "beta": 1.0 / 9.0, "loss_weight": 1.0},
    "test_cfg": {
        "nms_pre": 300,
        "max_per_img": 200,
        "nms": {"type": "nms", "iou_threshold": 0.8},
        "min_bbox_size": 0,
    },
}
ROI = {
    "type": "OrientedStandardRoIHead",
    "bbox_roi_extractor": {
        "type": "RotatedSingleRoIExtractor",
        "roi_layer": {"type": "RoIAlignRotated", "out_size": 7, "sample_num": 2, "clockwise": True},
        "out_channels": 16,
        "finest_scale": 16,
        "featmap_strides": [4, 8, 16, 32],
    },
    "bbox_head": {
        "type": "RotatedShared2FCBBoxHead",
        "in_channels": 16,
        "fc_out_channels": 32,
        "roi_feat_size": 7,
        "num_classes": 5,
        "bbox_coder": {
            "type": "DeltaXYWHAOBBoxCoder",
            "angle_range": "le90",
            "norm_factor": None,
            "edge_swap": True,
            "proj_xy": True,
            "target_means": (0.0,) * 5,
            "target_stds": (0.1, 0.1, 0.2, 0.2, 0.1),
        },
        "reg_class_agnostic": True,
        "loss_cls": {"type": "CrossEntropyLoss", "use_sigmoid": False, "loss_weight": 1.0},
        "loss_bbox": {"type": "SmoothL1Loss", "beta": 1.0, "loss_weight": 1.0},
    },
    "test_cfg": {
        "nms_pre": 2000,
        "min_bbox_size": 0,
        "score_thr": 0.05,
        "nms": {"iou_thr": 0.1},
        "max_per_img": 300,
    },
}


def _metas(height: int, width: int, batch: int) -> list[dict[str, Any]]:
    """Image metas for an unscaled, unpadded batch.

    Args:
        height: Image height.
        width: Image width.
        batch: Batch size.

    Returns:
        mmdet ``img_metas``.
    """
    shape = (height, width, 3)
    return [
        {
            "img_shape": shape,
            "pad_shape": shape,
            "ori_shape": shape,
            "scale_factor": np.ones(4, dtype=np.float32),
        }
        for _ in range(batch)
    ]


SAMPLE_STRIDE = 7919


def sample_index(numel: int, samples: int) -> torch.Tensor:
    """Deterministic spread of flat indices used to sample large tensors.

    Args:
        numel: Number of elements of the sampled tensor.
        samples: Number of indices.

    Returns:
        ``(samples,)`` int64 indices ``(arange(samples) * 7919) % numel``.
    """
    return (torch.arange(samples, dtype=torch.int64) * SAMPLE_STRIDE) % numel


def _store(
    out: dict[str, Any], key: str, tensor: torch.Tensor, limit: int = 10_000, samples: int = 2048
) -> None:
    """Store a tensor whole, or a deterministic sample of its values when it is large.

    Args:
        out: Fixture dictionary.
        key: Entry name.
        tensor: Tensor to store.
        limit: Largest number of elements stored whole.
        samples: Number of sampled values for larger tensors (see ``sample_index``).
    """
    tensor = tensor.detach().contiguous()
    if tensor.numel() <= limit:
        out[key] = tensor
        return
    out[f"{key}/shape"] = torch.tensor(tensor.shape)
    out[f"{key}/values"] = tensor.flatten()[sample_index(tensor.numel(), samples)]


def _half_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Round float parameters to float16-representable values and return a float16 state dict.

    Args:
        module: Module whose float parameters are rounded in place.

    Returns:
        State dict with float tensors stored as float16 (upcasting is exact), without the
        recomputable ``relative_position_index`` buffers.
    """
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(param.half().float())
    return {
        k: (v.half() if v.is_floating_point() else v.clone())
        for k, v in module.state_dict().items()
        if not k.endswith("relative_position_index")
    }


def pixels_to_input(pixels: torch.Tensor) -> torch.Tensor:
    """Network input from stored pixels: 2x nearest upsampling, then ``(p - 128) / 32``.

    Every step is exact, so the eosgg tests rebuild bit-identical inputs.

    Args:
        pixels: ``(B, 3, H, W)`` uint8.

    Returns:
        ``(B, 3, 2H, 2W)`` float32.
    """
    up = pixels.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    return (up.float() - 128.0) / 32.0


def _dump_coders(out: dict[str, Any], gen: torch.Generator) -> None:
    """Store encode / decode references of the two Oriented R-CNN box coders.

    Args:
        out: Fixture dictionary.
        gen: Random generator.
    """
    from mmrotate.core.bbox.coder import DeltaXYWHAOBBoxCoder, MidpointOffsetCoder

    n = 256
    centre = torch.rand(n, 2, generator=gen) * 500
    size = torch.rand(n, 2, generator=gen) * 120 + 4
    anchors = torch.cat([centre - size / 2, centre + size / 2], dim=1)
    wh = torch.rand(n, 2, generator=gen) * 150 + 2
    angle = (torch.rand(n, generator=gen) - 0.5) * math.pi
    boxes = torch.cat(
        [
            centre + torch.randn(n, 2, generator=gen) * 10,
            wh.max(1, keepdim=True)[0],
            wh.min(1, keepdim=True)[0],
            angle[:, None],
        ],
        dim=1,
    )
    boxes[:8, 4] = torch.tensor([0.0, -math.pi / 2, math.pi / 4, -math.pi / 4] * 2)
    boxes[8:12, 3] = boxes[8:12, 2]  # squares
    rpn = MidpointOffsetCoder(
        angle_range="le90", target_means=[0.0] * 6, target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]
    )
    deltas6 = torch.randn(n, 6, generator=gen) * 0.5
    deltas6[:4] *= 20  # exercise the clamps
    out["coder/anchors"] = anchors
    out["coder/boxes"] = boxes
    out["coder/midpoint/encoded"] = rpn.encode(anchors, boxes)
    out["coder/midpoint/deltas"] = deltas6
    out["coder/midpoint/decoded"] = rpn.decode(anchors, deltas6)

    roi = DeltaXYWHAOBBoxCoder(
        angle_range="le90",
        norm_factor=None,
        edge_swap=True,
        proj_xy=True,
        target_means=(0.0,) * 5,
        target_stds=(0.1, 0.1, 0.2, 0.2, 0.1),
    )
    proposals = boxes.flip(0).clone()
    deltas5 = torch.randn(n, 5, generator=gen)
    deltas5[:4] *= 20
    out["coder/proposals"] = proposals
    out["coder/xywha/encoded"] = roi.encode(proposals, boxes)
    out["coder/xywha/deltas"] = deltas5
    out["coder/xywha/decoded"] = roi.decode(proposals, deltas5)
    out["coder/xywha/decoded_clamped"] = roi.decode(proposals, deltas5, max_shape=(300, 400))


@app.command(help="Dump tiny random-weight component fixtures (small, committed).")
def components(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "detector_parity_v1.pt"
    ),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump the component fixtures.

    Args:
        output: Output file.
        seed: Random seed.
    """
    build_backbone, build_neck, build_head = _builders()
    import mmcv
    import mmdet
    import mmrotate

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/seed": seed,
        "meta/torch": str(torch.__version__),
        "meta/mmcv": str(mmcv.__version__),
        "meta/mmdet": str(mmdet.__version__),
        "meta/mmrotate": str(mmrotate.__version__),
        "meta/configs": {"swin": SWIN, "fpn": FPN, "rpn": RPN, "roi": ROI},
    }

    swin = build_backbone(SWIN)
    _randomise(swin, gen)
    fpn = build_neck(FPN)
    _randomise(fpn, gen)
    rpn = build_head(RPN)
    _randomise(rpn, gen)
    roi = build_head(ROI)
    _randomise(roi, gen)
    with torch.no_grad():
        # Varied objectness, and box deltas small enough to give plausible boxes.
        rpn.rpn_cls.bias.copy_(torch.randn(rpn.rpn_cls.bias.shape, generator=gen))
        rpn.rpn_reg.weight.mul_(0.1)
        roi.bbox_head.fc_reg.weight.mul_(0.1)
    for name, module in (("swin", swin), ("fpn", fpn), ("rpn", rpn), ("roi", roi)):
        out[f"{name}/state_dict"] = _half_state(module)

    with torch.no_grad():
        # "main": every stage's padded map is larger than one window. "small": the last stage
        # (5 x 6) fits in one window; mmdet still shifts there, torchvision's Swin does not.
        for tag, shape in (("main", (2, 3, 128, 144)), ("small", (1, 3, 80, 96))):
            pixels = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
            out[f"swin/{tag}/pixels"] = pixels
            for i, feat in enumerate(swin(pixels_to_input(pixels))):
                _store(out, f"swin/{tag}/out{i}", feat)
        feats = swin(pixels_to_input(out["swin/main/pixels"]))
        pyramid = fpn(feats)
        for i, level in enumerate(pyramid):
            _store(out, f"fpn/out{i}", level)
        cls_scores, bbox_preds = rpn(pyramid)
        for i, (c, b) in enumerate(zip(cls_scores, bbox_preds, strict=True)):
            _store(out, f"rpn/cls{i}", c)
            _store(out, f"rpn/reg{i}", b)
        anchors = rpn.anchor_generator.grid_priors([c.shape[-2:] for c in cls_scores], device="cpu")
        for i, a in enumerate(anchors):
            _store(out, f"rpn/anchors{i}", a)
        metas = _metas(256, 288, 2)
        proposals = rpn.simple_test_rpn(pyramid, metas)
        for i, p in enumerate(proposals):
            out[f"rpn/proposals{i}"] = p
        rois = torch.cat(
            [torch.cat((p.new_full((len(p), 1), i), p[:, :5]), 1) for i, p in enumerate(proposals)]
        )
        bbox_results = roi._bbox_forward(pyramid, rois)
        out["roi/rois"] = rois
        out["roi/cls_score"] = bbox_results["cls_score"]
        out["roi/bbox_pred"] = bbox_results["bbox_pred"]
        _store(out, "roi/bbox_feats", bbox_results["bbox_feats"])
        det_bboxes, det_labels = roi.simple_test_bboxes(
            pyramid, metas, proposals, roi.test_cfg, rescale=False
        )
        for i, (b, lab) in enumerate(zip(det_bboxes, det_labels, strict=True)):
            out[f"roi/dets{i}"] = b
            out[f"roi/labels{i}"] = lab
    _dump_coders(out, gen)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {len(out)} entries to {output} ({output.stat().st_size / 1e6:.2f} MB)")


@app.command(help="Run one branch of the real HOD-Net checkpoint on an image crop.")
def checkpoint(
    weights: Annotated[Path, typer.Argument(exists=True, help="OBB_swin_L_OBD.pth")],
    image: Annotated[Path, typer.Argument(exists=True, help="A STAR image (PNG).")],
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "data" / "processed" / "hodnet_branch_parity_v1.pt"
    ),
    branch: Annotated[str, typer.Option(help="'' for branch 0, '_d2' for the second.")] = "",
    x: Annotated[int, typer.Option(help="Crop left edge.")] = 0,
    y: Annotated[int, typer.Option(help="Crop top edge.")] = 0,
    size: Annotated[int, typer.Option(help="Crop side (multiple of 32).")] = 512,
) -> None:
    """Dump the checkpoint fixture.

    Args:
        weights: HOD-Net OBB checkpoint.
        image: Source image.
        output: Output file.
        branch: Key suffix of the branch to run.
        x: Crop left.
        y: Crop top.
        size: Crop side.
    """
    build_backbone, build_neck, build_head = _builders()
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    cfg_path = REPO_ROOT / "legacy" / "configs" / "RSOBB" / "STAR_obb_sgdet.py"
    namespace: dict[str, Any] = {}
    exec(compile(cfg_path.read_text(), str(cfg_path), "exec"), namespace)
    model_cfg = namespace["model"]
    backbone_cfg = dict(model_cfg["backbone"], init_cfg=None)
    rpn_cfg = dict(model_cfg["rpn_head"], test_cfg=model_cfg["test_cfg"]["rpn"])
    roi_cfg = dict(model_cfg["roi_head"], test_cfg=model_cfg["test_cfg"]["rcnn"])
    parts = {
        "backbone": build_backbone(backbone_cfg),
        "neck": build_neck(model_cfg["neck"]),
        "rpn_head": build_head(rpn_cfg),
        "roi_head": build_head(roi_cfg),
    }
    state = torch.load(weights, map_location="cpu")["state_dict"]
    for name, module in parts.items():
        prefix = f"{name}{branch}."
        sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        missing, unexpected = module.load_state_dict(sub, strict=False)
        typer.echo(f"{name}: {len(sub)} tensors, missing {missing}, unexpected {unexpected}")

    with Image.open(image) as im:
        crop = im.convert("RGB").crop((x, y, x + size, y + size))
    pixels = np.asarray(crop, dtype=np.uint8)
    png = io.BytesIO()
    crop.save(png, format="PNG")
    tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float()
    tensor = (tensor - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    tensor = tensor[None]
    with torch.no_grad():
        feats = parts["neck"](parts["backbone"](tensor))
        metas = _metas(size, size, 1)
        proposals = parts["rpn_head"].simple_test_rpn(feats, metas)
        dets, labels = parts["roi_head"].simple_test_bboxes(
            feats, metas, proposals, parts["roi_head"].test_cfg, rescale=False
        )
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/branch": branch,
        "meta/source": f"{image.name} crop ({x}, {y}, {size})",
        "image_png": torch.frombuffer(bytearray(png.getvalue()), dtype=torch.uint8),
        "proposals": proposals[0],
        "dets": dets[0],
        "labels": labels[0],
    }
    for i, feat in enumerate(feats):
        _store(out, f"fpn{i}", feat, limit=0)
        out[f"fpn{i}/mean"] = feat.mean()
        out[f"fpn{i}/std"] = feat.std()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB): "
        f"{len(proposals[0])} proposals, {len(dets[0])} detections"
    )


def _legacy_hodnet_class() -> Any:  # noqa: ANN401 (the legacy class is untyped)
    """Import the STAR toolkit's ``RotatedTwoStageDetector_Mul`` from its source file.

    The ``maskrcnn_benchmark`` package is not importable (it needs compiled extensions), so
    the module is loaded by path with stubs for the two toolkit modules it imports and does
    not use at inference.

    Returns:
        The ``RotatedTwoStageDetector_Mul`` class.
    """
    import importlib.util

    _stub_maskrcnn_benchmark()
    base = ModuleType("maskrcnn_benchmark.modeling.detector.base_RS")
    base.BaseDetector = torch.nn.Module  # type: ignore[attr-defined]
    image_list = ModuleType("maskrcnn_benchmark.structures.image_list")
    image_list.to_image_list = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules.setdefault("maskrcnn_benchmark.structures", ModuleType("structures"))
    sys.modules[base.__name__] = base
    sys.modules[image_list.__name__] = image_list
    path = REPO_ROOT / "legacy/maskrcnn_benchmark/modeling/detector/two_stage_RS_multi_12.py"
    spec = importlib.util.spec_from_file_location("legacy_two_stage_rs_multi_12", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RotatedTwoStageDetector_Mul


@app.command(help="Run the legacy HOD-Net large-image inference on a whole image.")
def hodnet(
    weights: Annotated[Path, typer.Argument(exists=True, help="OBB_swin_L_OBD.pth")],
    image: Annotated[Path, typer.Argument(exists=True, help="A STAR image (PNG).")],
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "data" / "processed" / "hodnet_parity_v1.pt"
    ),
) -> None:
    """Dump the legacy ``simple_test`` output of both HOD-Net branches on one image.

    Args:
        weights: HOD-Net OBB checkpoint.
        image: Source image.
        output: Output file.
    """
    build_backbone, build_neck, build_head = _builders()
    from PIL import Image

    detector_cls = _legacy_hodnet_class()
    Image.MAX_IMAGE_PIXELS = None
    cfg_path = REPO_ROOT / "legacy" / "configs" / "RSOBB" / "STAR_obb_sgdet.py"
    namespace: dict[str, Any] = {}
    exec(compile(cfg_path.read_text(), str(cfg_path), "exec"), namespace)
    model_cfg = namespace["model"]
    state = torch.load(weights, map_location="cpu")["state_dict"]

    def load(module: torch.nn.Module, prefix: str) -> torch.nn.Module:
        """Load the checkpoint entries under a prefix into a module.

        Args:
            module: Module to fill.
            prefix: Component prefix, e.g. ``"backbone_d2."``.

        Returns:
            The module.
        """
        sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        module.load_state_dict(sub)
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
    torch.nn.Module.__init__(detector)
    detector.all_extract_feat = [torch.nn.Sequential(b, n) for b, n, _, _ in branches]
    detector.all_RPN = [rpn for _, _, rpn, _ in branches]
    detector.all_ROI = [roi for _, _, _, roi in branches]

    with Image.open(image) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())
    tensor = pixels.permute(2, 0, 1).float()
    tensor = (tensor - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    with torch.no_grad():
        per_class, logits, _ = detector.simple_test(tensor[None], None)
    dets, labels, cls_logits = [], [], []
    for label, (boxes, scores) in enumerate(zip(per_class[0], logits, strict=True)):
        if len(boxes) == 0:
            continue
        dets.append(torch.from_numpy(np.asarray(boxes, dtype=np.float32)))
        labels.append(torch.full((len(boxes),), label, dtype=torch.long))
        cls_logits.append(torch.from_numpy(np.asarray(scores, dtype=np.float32)).reshape(-1, 49))
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/image": image.name,
        "meta/size": tuple(pixels.shape[:2]),
        "dets": torch.cat(dets),
        "labels": torch.cat(labels),
        "class_logits": torch.cat(cls_logits),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {output}: {len(out['dets'])} detections on {image.name} {out['meta/size']}")


if __name__ == "__main__":
    app()
