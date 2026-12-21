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
from eosgg.data.star_annotations import Split, read_cache
from eosgg.evaluation.detection import DetectionEvaluator
from eosgg.models.convert import load_hodnet, load_mmdet_checkpoint, save_hodnet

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
) -> None:
    """Detect objects and write ``<output>/<image stem>.pt`` files.

    Each file holds ``boxes`` (``(N, 5)`` le90 for an oriented checkpoint, ``(N, 4)``
    ``x1, y1, x2, y2`` for a horizontal one), ``scores`` ``(N,)``, ``labels`` ``(N,)``
    (classes from 1), ``class_logits`` ``(N, C + 1)`` and ``classes`` (names, when known).
    Horizontal checkpoints also write ``boxes_per_class`` ``(N, C + 1, 4)``, each
    detection's box regressed for every class.

    Args:
        checkpoint: Detector checkpoint.
        images: Images to process.
        output: Output folder.
        device: Torch device.
        score_thr: Minimum score kept.
        skip_existing: Skip images with an existing output file (to resume a long run).
        tf32: Allow TF32 in cuDNN convolutions and CUDA matmuls.
    """
    if skip_existing:
        images = [p for p in images if not (output / f"{p.stem}.pt").exists()]
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        _predict(checkpoint, images, output, device, score_thr)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous


@app.command(
    help=(
        "Score the detections written by 'eosgg detector predict' against the annotations: "
        "per-class AP and mAP, by default PASCAL VOC 2007 (11-point AP) at IoU 0.5 as in the "
        "STAR benchmark. Ground-truth boxes take the box type of the detections."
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
        output: JSON file for the metrics.
    """
    vocab, images = read_cache(annotations)
    files = annotated_predictions(detections, images, split)
    evaluator = DetectionEvaluator(
        vocab.num_classes, iou_threshold=iou_threshold, mode=mode, pixel_offset=pixel_offset
    )
    for path, record in files:
        det = torch.load(path, map_location="cpu", weights_only=False)
        box_type: Literal["obb", "hbb"] = "obb" if det["boxes"].shape[-1] == 5 else "hbb"
        evaluator.update(
            det["boxes"],
            det["labels"],
            det["scores"],
            ground_truth_boxes(record, box_type),
            torch.from_numpy(record.labels),
        )
    metrics = evaluator.compute()
    classes = list(vocab.classes[1:])
    typer.echo(metrics.summary(classes))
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
        }
        output.write_text(json.dumps(result, indent=2) + "\n")
        typer.echo(f"wrote {output}")


def _predict(
    checkpoint: Path, images: list[Path], output: Path, device: str, score_thr: float
) -> None:
    """Run HOD-Net on each image and write its detections file.

    Args:
        checkpoint: eosgg or published HOD-Net checkpoint (oriented or horizontal boxes;
            the tiling settings follow the box type).
        images: RGB images to process.
        output: Folder that receives ``<image stem>.pt`` files.
        device: Torch device.
        score_thr: Minimum score kept.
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
        det = model.detect(pixels.to(device))
        det = det.index(det.scores >= score_thr)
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
        torch.save(result, target)
        typer.echo(f"{path.name}: {len(det)} detections -> {target}")
