r"""Dump horizontal-box (HBB) HOD-Net reference outputs for the eosgg detector tests.

The STAR toolkit runs its HBB detector with ``legacy/lib_mmdet`` installed as ``mmdet``
(``INSTALL.md``), a fork whose ``StandardRoIHead`` and ``multiclass_nms`` also return the
classifier logits and the boxes of every class of each detection (``large=True``). This
script uses that fork, so run it with::

    PYTHONPATH=legacy/lib_mmdet:legacy/mmrote_RS \\
        .venv-legacy/bin/python scripts/legacy/dump_hbb_fixtures.py components

Commands:

- ``components``: tiny random-weight RPN and RoI heads with the HBB configuration (apart from
  the sizes), the box coder and the multi-class NMS, on random features. Small; committed.
- ``checkpoint``: one branch of the real ``HBB_swin_L_OBD.pth`` on an image crop.
- ``hodnet``: the legacy ``TwoStageDetector_RS_HBB.simple_test`` on a whole image (both
  branches), for local tests that need the 4 GB weights.
"""

import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any

import numpy as np
import torch
import typer

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_VERSION = 1
HBB_CONFIG = REPO_ROOT / "legacy" / "configs" / "RSHBB" / "STAR_hbb_sgdet.py"

app = typer.Typer(add_completion=False, rich_markup_mode=None, no_args_is_help=True)


def _tools() -> ModuleType:
    """Import ``dump_detector_fixtures.py`` for its stubs, builders and fixture helpers.

    Returns:
        The module.
    """
    path = Path(__file__).with_name("dump_detector_fixtures.py")
    spec = importlib.util.spec_from_file_location("dump_detector_fixtures", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TOOLS = _tools()


def _builders() -> tuple[Any, Any, Any]:
    """Stub the toolkit modules ``lib_mmdet`` imports, then return the mm builders.

    Returns:
        ``(build_backbone, build_neck, build_head)`` from ``dump_detector_fixtures``.
    """
    TOOLS._stub_maskrcnn_benchmark()
    name = "maskrcnn_benchmark.modeling.detector.two_stage_RS_HBB_small"
    stub = ModuleType(name)
    stub.TwoStageDetector_RS_HBB_small = type("TwoStageDetector_RS_HBB_small", (), {})  # type: ignore[attr-defined]
    sys.modules[name] = stub
    return TOOLS._builders()  # type: ignore[no-any-return]


RPN = {
    "type": "RPNHead",
    "in_channels": 16,
    "feat_channels": 16,
    "anchor_generator": {
        "type": "AnchorGenerator",
        "scales": [8],
        "ratios": [0.5, 1.0, 2.0],
        "strides": [4, 8, 16, 32, 64],
    },
    "bbox_coder": {
        "type": "DeltaXYWHBBoxCoder",
        "target_means": [0.0] * 4,
        "target_stds": [1.0] * 4,
    },
    "loss_cls": {"type": "CrossEntropyLoss", "use_sigmoid": True, "loss_weight": 1.0},
    "loss_bbox": {"type": "L1Loss", "loss_weight": 1.0},
    "test_cfg": {
        "nms_pre": 300,
        "max_per_img": 200,
        "nms": {"type": "nms", "iou_threshold": 0.7},
        "min_bbox_size": 0,
    },
}
ROI = {
    "type": "StandardRoIHead",
    "bbox_roi_extractor": {
        "type": "SingleRoIExtractor",
        "roi_layer": {"type": "RoIAlign", "output_size": 7, "sampling_ratio": 0},
        "out_channels": 16,
        "finest_scale": 16,
        "featmap_strides": [4, 8, 16, 32],
    },
    "bbox_head": {
        "type": "Shared2FCBBoxHead",
        "in_channels": 16,
        "fc_out_channels": 32,
        "roi_feat_size": 7,
        # The fork's multiclass_nms hardcodes 48 classes in its large=True path.
        "num_classes": 48,
        "bbox_coder": {
            "type": "DeltaXYWHBBoxCoder",
            "target_means": [0.0] * 4,
            "target_stds": [0.1, 0.1, 0.2, 0.2],
        },
        "reg_class_agnostic": False,
        "loss_cls": {"type": "CrossEntropyLoss", "use_sigmoid": False, "loss_weight": 1.0},
        "loss_bbox": {"type": "L1Loss", "loss_weight": 1.0},
    },
    "test_cfg": {
        "score_thr": 0.05,
        "nms": {"type": "nms", "iou_threshold": 0.5},
        "max_per_img": 100,
    },
}


def _detections(
    results: list[np.ndarray], logits: list[Any], per_class: list[Any]
) -> dict[str, torch.Tensor]:
    """Flatten the fork's per-class lists into tensors (class-major order).

    Args:
        results: Per class, ``(n, 5)`` ``(x1, y1, x2, y2, score)``.
        logits: Per class, ``(n, 49)`` classifier logits (background last).
        per_class: Per class, ``(n, 49, 4)`` boxes of every class (column 0 repeats class 1).

    Returns:
        ``dets (N, 5)``, ``labels (N,)`` (0-based, mmdet order), ``logits (N, 49)`` and
        ``boxes_per_class (N, 49, 4)``.
    """
    dets, labels, cls, boxes = [], [], [], []
    for label, (d, c, b) in enumerate(zip(results, logits, per_class, strict=True)):
        if len(d) == 0:
            continue
        dets.append(torch.as_tensor(np.asarray(d, dtype=np.float32)))
        labels.append(torch.full((len(d),), label, dtype=torch.long))
        cls.append(torch.as_tensor(np.asarray(c, dtype=np.float32)).reshape(-1, 49))
        boxes.append(torch.as_tensor(np.asarray(b, dtype=np.float32)).reshape(-1, 49, 4))
    if not dets:
        return {
            "dets": torch.zeros(0, 5),
            "labels": torch.zeros(0, dtype=torch.long),
            "logits": torch.zeros(0, 49),
            "boxes_per_class": torch.zeros(0, 49, 4),
        }
    return {
        "dets": torch.cat(dets),
        "labels": torch.cat(labels),
        "logits": torch.cat(cls),
        "boxes_per_class": torch.cat(boxes),
    }


def _dump_coder(out: dict[str, Any], gen: torch.Generator) -> None:
    """Store decode references of the HBB box coder, class-agnostic and class-specific.

    Args:
        out: Fixture dictionary.
        gen: Random generator.
    """
    from mmdet.core.bbox.coder import DeltaXYWHBBoxCoder

    n = 256
    centre = torch.rand(n, 2, generator=gen) * 500
    size = torch.rand(n, 2, generator=gen) * 120 + 1
    rois = torch.cat([centre - size / 2, centre + size / 2], dim=1)
    deltas = torch.randn(n, 4, generator=gen)
    deltas[:4] *= 20  # exercise the clamps
    rpn = DeltaXYWHBBoxCoder(target_means=[0.0] * 4, target_stds=[1.0] * 4)
    roi = DeltaXYWHBBoxCoder(target_means=[0.0] * 4, target_stds=[0.1, 0.1, 0.2, 0.2])
    per_class = torch.randn(n, 12, generator=gen)
    out["coder/rois"] = rois
    out["coder/deltas"] = deltas
    out["coder/rpn"] = rpn.decode(rois, deltas, max_shape=(300, 400))
    out["coder/rpn_unclipped"] = rpn.decode(rois, deltas)
    out["coder/per_class_deltas"] = per_class
    out["coder/roi_per_class"] = roi.decode(rois, per_class, max_shape=(300, 400))


def _dump_nms(out: dict[str, Any], gen: torch.Generator) -> None:
    """Store the fork's ``multiclass_nms(large=True)`` on crafted inputs.

    One case stays under mmcv's 10,000-candidate split threshold (offset trick), one goes over
    it (per-class loop).

    Args:
        out: Fixture dictionary.
        gen: Random generator.
    """
    from mmdet.core.post_processing.bbox_nms import multiclass_nms

    # 150 boxes x 48 classes stays under mmcv's 10,000-candidate split; 210 x 48 goes over it.
    for tag, n, thr in (("small", 150, 0.05), ("split", 210, 0.0)):
        centre = torch.rand(n, 1, 2, generator=gen) * 300
        size = torch.rand(n, 48, 2, generator=gen) * 60 + 2
        jitter = torch.randn(n, 48, 2, generator=gen) * 3
        boxes = torch.cat([centre + jitter - size / 2, centre + jitter + size / 2], dim=2)
        boxes = boxes.half().float()  # stored as float16 without loss
        scores = (torch.randn(n, 49, generator=gen) * 3).softmax(-1)  # float32: no ties
        dets, labels, select, per_class = multiclass_nms(
            boxes.reshape(n, -1),
            scores,
            thr,
            {"type": "nms", "iou_threshold": 0.5},
            100,
            large=True,
        )
        select_t = torch.tensor(select, dtype=torch.long)
        expected = torch.cat([boxes[:, :1], boxes], dim=1)[select_t]
        assert torch.equal(per_class, expected), "per-class boxes are not the selected rows"
        out[f"nms/{tag}/boxes"] = boxes.half()
        out[f"nms/{tag}/scores"] = scores
        out[f"nms/{tag}/score_thr"] = torch.tensor(thr)
        out[f"nms/{tag}/dets"] = dets
        out[f"nms/{tag}/labels"] = labels
        out[f"nms/{tag}/select"] = select_t


@app.command(help="Dump tiny random-weight HBB component fixtures (small, committed).")
def components(
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "tests" / "fixtures" / "hbb_detector_parity_v1.pt"
    ),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Dump the component fixtures.

    Args:
        output: Output file.
        seed: Random seed.
    """
    _, _, build_head = _builders()
    import mmcv
    import mmdet

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/seed": seed,
        "meta/torch": str(torch.__version__),
        "meta/mmcv": str(mmcv.__version__),
        "meta/mmdet": str(mmdet.__version__),
        "meta/configs": {"rpn": RPN, "roi": ROI},
    }
    rpn = build_head(RPN)
    TOOLS._randomise(rpn, gen)
    roi = build_head(ROI)
    TOOLS._randomise(roi, gen)
    with torch.no_grad():
        rpn.rpn_cls.bias.copy_(torch.randn(rpn.rpn_cls.bias.shape, generator=gen))
        rpn.rpn_reg.weight.mul_(0.1)
        roi.bbox_head.fc_reg.weight.mul_(0.1)
        # Confident classes, so that detections pass the 0.05 score threshold.
        roi.bbox_head.fc_cls.weight.mul_(40.0)
    out["rpn/state_dict"] = TOOLS._half_state(rpn)
    out["roi/state_dict"] = TOOLS._half_state(roi)

    height, width = 160, 224
    pyramid = [
        torch.randn(2, 16, -(-height // s), -(-width // s), generator=gen).half().float()
        for s in (4, 8, 16, 32, 64)
    ]
    for i, level in enumerate(pyramid):
        out[f"pyramid{i}"] = level.half()  # float16 values, stored without loss
    with torch.no_grad():
        metas = TOOLS._metas(height, width, 2)
        proposals = rpn.simple_test_rpn(pyramid, metas)
        for i, p in enumerate(proposals):
            out[f"rpn/proposals{i}"] = p
        rois = torch.cat(
            [torch.cat((p.new_full((len(p), 1), i), p[:, :4]), 1) for i, p in enumerate(proposals)]
        )
        results = roi._bbox_forward(pyramid, rois)
        out["roi/rois"] = rois
        TOOLS._store(out, "roi/cls_score", results["cls_score"])
        TOOLS._store(out, "roi/bbox_pred", results["bbox_pred"])
        pooled = roi._bbox_forward(pyramid, rois, flag=True)
        TOOLS._store(out, "roi/pooled", pooled)
        TOOLS._store(out, "roi/shared", roi.bbox_head(pooled, flag=True))
        per_image, logits, per_class = roi.simple_test(
            pyramid, proposals, metas, large=True, rescale=False
        )
        for i in range(len(proposals)):
            for key, value in _detections(per_image[i], logits[i], per_class[i]).items():
                out[f"roi/{key}{i}"] = value
    _dump_coder(out, gen)
    _dump_nms(out, gen)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {len(out)} entries to {output} ({output.stat().st_size / 1e6:.2f} MB)")


def _model_config() -> dict[str, Any]:
    """The HBB HOD-Net model config of the STAR toolkit.

    Returns:
        The ``model`` dict of ``configs/RSHBB/STAR_hbb_sgdet.py``.
    """
    namespace: dict[str, Any] = {}
    exec(compile(HBB_CONFIG.read_text(), str(HBB_CONFIG), "exec"), namespace)
    model: dict[str, Any] = namespace["model"]
    return model


def _branches(weights: Path) -> list[tuple[Any, Any, Any, Any]]:
    """Build both HOD-Net HBB branches from a checkpoint.

    Args:
        weights: ``HBB_swin_L_OBD.pth`` or an ``LHBB_RPCM_*.pth`` checkpoint.

    Returns:
        ``[(backbone, neck, rpn_head, roi_head)]`` for the ``""`` and ``"_d2"`` branches.
    """
    build_backbone, build_neck, build_head = _builders()
    cfg = _model_config()
    state = torch.load(weights, map_location="cpu")["state_dict"]

    def load(module: torch.nn.Module, prefix: str) -> torch.nn.Module:
        """Load the checkpoint entries under a prefix into a module.

        Args:
            module: Module to fill.
            prefix: Component prefix, e.g. ``"backbone_d2."``.

        Returns:
            The module, in eval mode.
        """
        sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        module.load_state_dict(sub)
        module.eval()  # not chained: mmdet's Swin ``train()`` returns None
        return module

    branches = []
    for suffix in ("", "_d2"):
        branches.append(
            (
                load(build_backbone(dict(cfg["backbone"], init_cfg=None)), f"backbone{suffix}."),
                load(build_neck(cfg["neck"]), f"neck{suffix}."),
                load(
                    build_head(dict(cfg["rpn_head"], test_cfg=cfg["test_cfg"]["rpn"])),
                    f"rpn_head{suffix}.",
                ),
                load(
                    build_head(dict(cfg["roi_head"], test_cfg=cfg["test_cfg"]["rcnn"])),
                    f"roi_head{suffix}.",
                ),
            )
        )
    return branches


def _normalised(pixels: np.ndarray) -> torch.Tensor:
    """Normalise RGB pixels like the legacy pipeline (float32).

    Args:
        pixels: ``(H, W, 3)`` uint8 RGB.

    Returns:
        ``(1, 3, H, W)`` float32.
    """
    tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float()
    mean = torch.tensor(TOOLS.MEAN)[:, None, None]
    std = torch.tensor(TOOLS.STD)[:, None, None]
    return ((tensor - mean) / std)[None]


@app.command(help="Run one branch of the real HBB HOD-Net checkpoint on an image crop.")
def checkpoint(
    weights: Annotated[Path, typer.Argument(exists=True, help="HBB_swin_L_OBD.pth")],
    image: Annotated[Path, typer.Argument(exists=True, help="A STAR image (PNG).")],
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "data" / "processed" / "hbb_branch_parity_v1.pt"
    ),
    x: Annotated[int, typer.Option(help="Crop left edge.")] = 0,
    y: Annotated[int, typer.Option(help="Crop top edge.")] = 0,
    size: Annotated[int, typer.Option(help="Crop side (multiple of 32).")] = 1024,
) -> None:
    """Dump the branch-0 outputs on a crop.

    Args:
        weights: HBB HOD-Net checkpoint.
        image: Source image.
        output: Output file.
        x: Crop left.
        y: Crop top.
        size: Crop side.
    """
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    backbone, neck, rpn, roi = _branches(weights)[0]
    with Image.open(image) as im:
        crop = im.convert("RGB").crop((x, y, x + size, y + size))
    png = io.BytesIO()
    crop.save(png, format="PNG")
    tensor = _normalised(np.asarray(crop, dtype=np.uint8))
    with torch.no_grad():
        feats = neck(backbone(tensor))
        metas = TOOLS._metas(size, size, 1)
        proposals = rpn.simple_test_rpn(feats, metas)
        per_image, logits, per_class = roi.simple_test(
            feats, proposals, metas, large=True, rescale=False
        )
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/source": f"{image.name} crop ({x}, {y}, {size})",
        "image_png": torch.frombuffer(bytearray(png.getvalue()), dtype=torch.uint8),
        "proposals": proposals[0],
        **_detections(per_image[0], logits[0], per_class[0]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {output}: {len(proposals[0])} proposals, {len(out['dets'])} detections")


def _legacy_hbb_class() -> Any:  # noqa: ANN401 (the legacy class is untyped)
    """Import the STAR toolkit's ``TwoStageDetector_RS_HBB`` from its source file.

    Returns:
        The class, with its module's device helpers pointed at the CPU.
    """
    _builders()  # registers the stubs the detector modules import
    path = REPO_ROOT / "legacy/maskrcnn_benchmark/modeling/detector/two_stage_RS_HBB.py"
    package = "maskrcnn_benchmark.modeling.detector"
    tools_path = path.with_name("img_split_bridge_tools_hbb.py")
    modules = []
    for name, file in (
        (f"{package}.img_split_bridge_tools_hbb", tools_path),
        (f"{package}.legacy_two_stage_rs_hbb", path),
    ):
        spec = importlib.util.spec_from_file_location(name, file)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        module.get_device = lambda: "cpu"  # type: ignore[attr-defined]
        modules.append(module)
    return modules[-1].TwoStageDetector_RS_HBB


@app.command(help="Run the legacy HBB HOD-Net large-image inference on a whole image.")
def hodnet(
    weights: Annotated[Path, typer.Argument(exists=True, help="HBB_swin_L_OBD.pth")],
    image: Annotated[Path, typer.Argument(exists=True, help="A STAR image (PNG).")],
    output: Annotated[Path, typer.Option(help="Fixture file to write.")] = (
        REPO_ROOT / "data" / "processed" / "hbb_hodnet_parity_v1.pt"
    ),
    pad: Annotated[int, typer.Option(help="Pad the image to a multiple of this (1: none).")] = 1,
) -> None:
    """Dump the legacy ``simple_test`` output of both HBB branches on one image.

    Args:
        weights: HBB HOD-Net checkpoint.
        image: Source image.
        output: Output file.
        pad: Size divisor of the zero padding after normalisation (SGDet pipelines use 32).
    """
    from PIL import Image

    detector_cls = _legacy_hbb_class()
    torch.Tensor.cuda = lambda self, *args, **kwargs: self  # type: ignore[method-assign]
    Image.MAX_IMAGE_PIXELS = None
    branches = _branches(weights)
    detector = detector_cls.__new__(detector_cls)
    torch.nn.Module.__init__(detector)
    detector.all_extract_feat = [torch.nn.Sequential(b, n) for b, n, _, _ in branches]
    detector.all_RPN = [rpn for _, _, rpn, _ in branches]
    detector.all_ROI = [roi for _, _, _, roi in branches]
    detector.extract_feat = detector.all_extract_feat[0]
    detector.rpn_head = detector.all_RPN[0]
    detector.roi_head = detector.all_ROI[0]

    with Image.open(image) as im:
        pixels = np.asarray(im.convert("RGB"), dtype=np.uint8)
    tensor = _normalised(pixels)
    if pad > 1:
        tensor = torch.nn.functional.pad(
            tensor, (0, -tensor.shape[-1] % pad, 0, -tensor.shape[-2] % pad)
        )
    with torch.no_grad():
        per_class, logits, boxes = detector.simple_test(tensor, None)
    out: dict[str, Any] = {
        "meta/fixture_version": FIXTURE_VERSION,
        "meta/image": image.name,
        "meta/size": tuple(pixels.shape[:2]),
        "meta/pad": pad,
        **_detections(per_class[0], logits, boxes),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output)
    typer.echo(f"wrote {output}: {len(out['dets'])} detections on {image.name} {out['meta/size']}")


if __name__ == "__main__":
    app()
