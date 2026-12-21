"""``eosgg detector``: convert HOD-Net checkpoints, detect objects and evaluate detections."""

import json
import logging
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import typer
from PIL import Image

from eosgg.cli.common import annotated_predictions
from eosgg.data.star import ground_truth_boxes
from eosgg.data.star_annotations import Split, StarImage, read_cache
from eosgg.data.tiling import window_objects
from eosgg.evaluation.detection import DetectionEvaluator
from eosgg.models.convert import load_hodnet, load_mmdet_checkpoint, save_hodnet
from eosgg.models.detectors.roi_head import Detections

app = typer.Typer(no_args_is_help=True, rich_markup_mode=None, help="Run the HOD-Net detector.")

logger = logging.getLogger(__name__)


@app.command(
    help=(
        "Convert a published HOD-Net checkpoint (OBB or HBB, both branches) into an eosgg "
        "checkpoint, with the classifier in the order of the eosgg vocabulary."
    )
)
def convert(
    checkpoint: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="mmrotate HOD-Net .pth file.")
    ],
    output: Annotated[Path, typer.Argument(help="eosgg checkpoint to write.")],
    annotations: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="eosgg annotation cache whose class order the classifier should follow; "
            "without it the checkpoint order is kept.",
        ),
    ] = None,
) -> None:
    """Convert a checkpoint.

    Args:
        checkpoint: mmrotate checkpoint.
        output: Output file.
        annotations: Annotation cache providing the vocabulary.

    Raises:
        typer.Exit: If the checkpoint has no class names or they do not match the vocabulary.
    """
    _, meta = load_mmdet_checkpoint(checkpoint)
    checkpoint_classes = list(meta.get("CLASSES", ()))
    if not checkpoint_classes:
        typer.echo("the checkpoint has no meta['CLASSES']", err=True)
        raise typer.Exit(code=1)
    class_names = checkpoint_classes
    if annotations is not None:
        vocab, _ = read_cache(annotations)
        class_names = list(vocab.classes[1:])
    try:
        model = load_hodnet(checkpoint, class_names)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    save_hodnet(model, output, class_names)
    typer.echo(f"wrote {output} ({len(class_names)} classes)")


@app.command(help="Detect objects in images with HOD-Net and save the detections (.pt).")
def predict(
    checkpoint: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="eosgg or mmrotate checkpoint.")
    ],
    images: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False, help="RGB images.")],
    output: Annotated[Path, typer.Option(help="Folder for one detections file per image.")] = Path(
        "outputs/detections"
    ),
    device: Annotated[str, typer.Option(help="Torch device, e.g. 'cuda' or 'cpu'.")] = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
    score_thr: Annotated[float, typer.Option(help="Drop detections scoring below this.")] = 0.0,
    skip_existing: Annotated[
        bool, typer.Option(help="Skip images whose detections file already exists.")
    ] = False,
    tf32: Annotated[
        bool,
        typer.Option(
            help="Use TF32 for CUDA convolutions and matmuls: about 1.6x faster, but scores move "
            "by about 1e-3, so detections near the 0.05 score threshold can differ from legacy."
        ),
    ] = False,
    patches: Annotated[
        bool,
        typer.Option(
            help="Detect every full-resolution patch of mmrotate's DOTA split with the full "
            "branch and keep them apart, for patch-level evaluation, instead of the "
            "whole-image pyramid."
        ),
    ] = False,
    patch_size: Annotated[int, typer.Option(help="Patch side, with --patches.")] = 1024,
    patch_gap: Annotated[
        int, typer.Option(help="Overlap between neighbouring patches, with --patches.")
    ] = 200,
) -> None:
    """Detect objects and write ``<output>/<image stem>.pt`` files.

    Each file holds ``boxes`` (``(N, 5)`` le90 for an oriented checkpoint, ``(N, 4)``
    ``x1, y1, x2, y2`` for a horizontal one), ``scores`` ``(N,)``, ``labels`` ``(N,)``
    (classes from 1), ``class_logits`` ``(N, C + 1)`` and ``classes`` (names, when known).
    Horizontal checkpoints also write ``boxes_per_class`` ``(N, C + 1, 4)``, each
    detection's box regressed for every class. With ``--patches`` the boxes are still in image
    pixels, and the file adds ``patches`` ``(K, 4)`` (the patch windows ``x1, y1, x2, y2``)
    and ``patch_index`` ``(N,)`` (the patch of each detection).

    Args:
        checkpoint: Detector checkpoint.
        images: Images to process.
        output: Output folder.
        device: Torch device.
        score_thr: Minimum score kept.
        skip_existing: Skip images with an existing output file (to resume a long run).
        tf32: Allow TF32 in cuDNN convolutions and CUDA matmuls.
        patches: Detect split patches instead of whole images.
        patch_size: Patch side.
        patch_gap: Patch overlap.
    """
    if skip_existing:
        images = [p for p in images if not (output / f"{p.stem}.pt").exists()]
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        split = (patch_size, patch_gap) if patches else None
        _predict(checkpoint, images, output, device, score_thr, split)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous


@app.command(
    help=(
        "Score the detections written by 'eosgg detector predict' against the annotations: "
        "per-class AP and mAP, by default PASCAL VOC 2007 (11-point AP) at IoU 0.5 as in the "
        "STAR benchmark. Ground-truth boxes take the box type of the detections. Detections "
        "from 'predict --patches' are scored patch by patch, as mmrotate scores a split "
        "dataset: each patch's ground truth is the objects with at least --iof-threshold of "
        "their polygon inside it."
    )
)
def evaluate(
    detections: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Folder of detection .pt files."),
    ],
    annotations: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="eosgg annotation cache (.h5)."),
    ],
    split: Annotated[
        Split | None,
        typer.Option(help="Require detections for every image of this split, and only those."),
    ] = None,
    iou_threshold: Annotated[float, typer.Option(help="Smallest IoU of a true positive.")] = 0.5,
    mode: Annotated[
        Literal["11points", "area"],
        typer.Option(help="AP interpolation: VOC 2007 11 points, or the area under the curve."),
    ] = "11points",
    pixel_offset: Annotated[
        float,
        typer.Option(
            help="Add this to x2 and y2 of horizontal boxes before the IoU (1: mmdet's "
            "use_legacy_coordinate)."
        ),
    ] = 0.0,
    iof_threshold: Annotated[
        float,
        typer.Option(
            help="Patch detections only: smallest fraction of an object's polygon inside a "
            "patch for the object to be part of its ground truth (mmrotate's split: 0.7)."
        ),
    ] = 0.7,
    output: Annotated[
        Path | None, typer.Option(dir_okay=False, help="Also write the metrics to this JSON file.")
    ] = None,
) -> None:
    """Evaluate detections.

    Args:
        detections: Folder of ``<image stem>.pt`` files from ``predict``.
        annotations: Annotation cache.
        split: Split that the detections must cover exactly.
        iou_threshold: IoU of a true positive.
        mode: AP interpolation.
        pixel_offset: Legacy horizontal-box width offset.
        iof_threshold: Patch ground-truth IoF threshold.
        output: JSON file for the metrics.

    Raises:
        typer.Exit: If the folder mixes whole-image and patch detections.
    """
    vocab, images = read_cache(annotations)
    files = annotated_predictions(detections, images, split)
    evaluator = DetectionEvaluator(
        vocab.num_classes, iou_threshold=iou_threshold, mode=mode, pixel_offset=pixel_offset
    )
    kinds = set()
    for path, record in files:
        det = torch.load(path, map_location="cpu", weights_only=False)
        kinds.add("patches" in det)
        if len(kinds) > 1:
            typer.echo(f"{detections} mixes whole-image and patch detections", err=True)
            raise typer.Exit(code=1)
        if "patches" in det:
            _update_patches(evaluator, det, record, iof_threshold)
            continue
        evaluator.update(
            det["boxes"],
            det["labels"],
            det["scores"],
            ground_truth_boxes(record, _box_type(det)),
            torch.from_numpy(record.labels),
        )
    metrics = evaluator.compute()
    classes = list(vocab.classes[1:])
    by_patch = kinds == {True}
    typer.echo(metrics.summary(classes, unit="patches" if by_patch else "images"))
    if by_patch:
        typer.echo(f"from {len(files)} images (object IoF >= {iof_threshold})")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "mean_ap": metrics.mean_ap,
            "classes": {
                name: {"ap": ap, "recall": recall, "num_gts": gts, "num_dets": dets}
                for name, ap, recall, gts, dets in zip(
                    classes,
                    metrics.ap,
                    metrics.recall,
                    metrics.num_gts,
                    metrics.num_dets,
                    strict=True,
                )
            },
            "num_images": metrics.num_images,
            "iou_threshold": iou_threshold,
            "mode": mode,
            "pixel_offset": pixel_offset,
            "patches": by_patch,
            "iof_threshold": iof_threshold if by_patch else None,
        }
        output.write_text(json.dumps(result, indent=2) + "\n")
        typer.echo(f"wrote {output}")


def _box_type(det: dict[str, torch.Tensor]) -> Literal["obb", "hbb"]:
    """Box type of a detections file.

    Args:
        det: Contents of a ``predict`` file.

    Returns:
        ``"obb"`` for ``(N, 5)`` boxes, else ``"hbb"``.
    """
    return "obb" if det["boxes"].shape[-1] == 5 else "hbb"


def _update_patches(
    evaluator: DetectionEvaluator,
    det: dict[str, torch.Tensor],
    record: StarImage,
    iof_threshold: float,
) -> None:
    """Score the patches of one image, each against the objects assigned to it.

    Args:
        evaluator: Accumulator, updated once per patch.
        det: Contents of a ``predict --patches`` file (boxes in image pixels).
        record: The image's annotations.
        iof_threshold: Smallest fraction of an object's polygon inside a patch.
    """
    windows = det["patches"]
    gt_boxes = ground_truth_boxes(record, _box_type(det))
    gt_labels = torch.from_numpy(record.labels)
    objects = window_objects(torch.from_numpy(record.polygons), windows, iof_threshold)
    for k, index in enumerate(objects):
        mine = det["patch_index"] == k
        evaluator.update(
            det["boxes"][mine],
            det["labels"][mine],
            det["scores"][mine],
            gt_boxes[index],
            gt_labels[index],
        )


def _predict(
    checkpoint: Path,
    images: list[Path],
    output: Path,
    device: str,
    score_thr: float,
    patches: tuple[int, int] | None = None,
) -> None:
    """Run HOD-Net on each image and write its detections file.

    Args:
        checkpoint: eosgg or published HOD-Net checkpoint (oriented or horizontal boxes;
            the tiling settings follow the box type).
        images: RGB images to process.
        output: Folder that receives ``<image stem>.pt`` files.
        device: Torch device.
        score_thr: Minimum score kept.
        patches: ``(size, gap)`` to detect split patches instead of whole images.
    """
    model = load_hodnet(checkpoint).to(device)
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    classes = list(stored.get("classes", stored.get("meta", {}).get("CLASSES", ())))
    del stored
    output.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = None
    for path in images:
        with Image.open(path) as im:
            pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
        windows: torch.Tensor | None = None
        if patches is None:
            det = model.detect(pixels.to(device))
            keep = det.scores >= score_thr
        else:
            windows, parts = model.detect_patches(pixels.to(device), *patches)
            det = Detections.cat(parts)
            patch_index = torch.repeat_interleave(
                torch.arange(len(parts)), torch.tensor([len(p) for p in parts], dtype=torch.long)
            )
            keep = (det.scores >= score_thr).cpu()
            patch_index = patch_index[keep]
        det = det.index(keep.to(det.scores.device))
        target = output / f"{path.stem}.pt"
        result: dict[str, object] = {
            "image": path.name,
            "boxes": det.boxes.cpu(),
            "scores": det.scores.cpu(),
            "labels": det.labels.cpu(),
            "class_logits": det.class_logits.cpu(),
            "classes": classes,
        }
        if det.boxes_per_class is not None:
            result["boxes_per_class"] = det.boxes_per_class.cpu()
        if windows is not None:
            result["patches"] = windows.cpu()
            result["patch_index"] = patch_index
        torch.save(result, target)
        where = f" in {len(windows)} patches" if windows is not None else ""
        typer.echo(f"{path.name}: {len(det)} detections{where} -> {target}")
