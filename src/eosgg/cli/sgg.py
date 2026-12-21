"""``eosgg sgg``: convert RPCM checkpoints, generate scene graphs and evaluate them."""

import json
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import typer
from PIL import Image

from eosgg.data.star_annotations import Split, StarImage, read_cache
from eosgg.evaluation.sgg import DEFAULT_KS, SceneGraphEvaluator
from eosgg.models.convert import load_mmdet_checkpoint
from eosgg.models.detectors.two_stage import BoxType
from eosgg.models.relation.head import SceneGraph
from eosgg.models.relation.pairs import allowed_class_pairs
from eosgg.models.sgg import SceneGraphGenerator, load_rpcm_checkpoint, load_sgg, save_sgg
from eosgg.ops.obb import poly2obb_min_area

app = typer.Typer(
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Scene graph generation with given boxes (PredCls, SGCls) or detected ones (SGDet).",
)

TaskOption = Literal["predcls", "sgcls", "sgdet"]


@app.command(
    help=(
        "Convert a published RPCM checkpoint (LOBB_RPCM_* with oriented boxes or LHBB_RPCM_* "
        "with horizontal boxes, for PredCls, SGCls or SGDet) into an eosgg scene graph "
        "checkpoint. The semantic filter's allowed class pairs are read from the annotation "
        "cache's training split; SGDet checkpoints keep both HOD-Net branches."
    )
)
def convert(
    checkpoint: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, help="mmrotate / mmdet RPCM .pth file."),
    ],
    output: Annotated[Path, typer.Argument(help="eosgg checkpoint to write.")],
    annotations: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="eosgg annotation cache (.h5)."),
    ],
    task: Annotated[TaskOption, typer.Option(help="Task the checkpoint was trained for.")],
) -> None:
    """Convert a checkpoint.

    Args:
        checkpoint: mmrotate RPCM checkpoint.
        output: Output file.
        annotations: Annotation cache (vocabulary and allowed class pairs).
        task: ``predcls``, ``sgcls`` or ``sgdet``.

    Raises:
        typer.Exit: If the checkpoint classes differ from the vocabulary.
    """
    vocab, images = read_cache(annotations)
    _, meta = load_mmdet_checkpoint(checkpoint)
    classes = list(vocab.classes[1:])
    if list(meta.get("CLASSES", classes)) != classes:
        typer.echo("the checkpoint classes do not match the vocabulary (names or order)", err=True)
        raise typer.Exit(code=1)
    allowed = allowed_class_pairs(images, len(classes))
    model = load_rpcm_checkpoint(checkpoint, task, allowed, classes)
    save_sgg(model, output, classes, list(vocab.predicates[1:]))
    typer.echo(
        f"wrote {output} ({task}, {model.box_type} boxes, {len(classes)} classes, "
        f"{len(vocab.predicates) - 1} predicates, {int(allowed.sum())} allowed class pairs)"
    )


@app.command(
    help=(
        "Generate the scene graphs of annotated images (given with --image, or a whole --split). "
        "PredCls and SGCls take the ground-truth boxes (and, for PredCls, classes) from the "
        "annotation cache; SGDet detects the objects with HOD-Net. Writes one .pt file per "
        "image."
    )
)
def predict(
    checkpoint: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="eosgg scene graph checkpoint.")
    ],
    dataset_root: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="Folder holding STAR-object/.")
    ],
    annotations: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="eosgg annotation cache (.h5)."),
    ],
    image: Annotated[
        list[str] | None, typer.Option(help="Image file name, e.g. 0701.png (repeatable).")
    ] = None,
    split: Annotated[
        Split | None, typer.Option(help="Predict every image of this split (after --image).")
    ] = None,
    skip_existing: Annotated[
        bool, typer.Option(help="Skip images whose scene graph file already exists.")
    ] = False,
    output: Annotated[Path, typer.Option(help="Folder for one scene graph file per image.")] = Path(
        "outputs/scene_graphs"
    ),
    device: Annotated[str, typer.Option(help="Torch device, e.g. 'cuda' or 'cpu'.")] = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
    gt_filter: Annotated[
        bool,
        typer.Option(
            help="Prune pairs with ground-truth classes, as the legacy evaluation did, instead "
            "of predicted ones: in SGCls the annotated classes, in horizontal-box SGDet the "
            "class of the annotated box each detection overlaps (IoU >= 0.5, else none). No "
            "effect in PredCls and oriented SGDet."
        ),
    ] = True,
    min_side: Annotated[
        float,
        typer.Option(
            help="PredCls, SGCls: drop objects whose box has a side shorter than this (the "
            "legacy oriented-box loader dropped sides under 2 pixels); 0 keeps every object."
        ),
    ] = 0.0,
    top: Annotated[int, typer.Option(help="Print this many best triplets per image.")] = 5,
    tf32: Annotated[
        bool, typer.Option(help="Use TF32 for CUDA convolutions and matmuls (faster, less exact).")
    ] = False,
) -> None:
    """Predict scene graphs and write ``<output>/<image stem>.pt`` files.

    Each file holds the :class:`~eosgg.models.relation.head.SceneGraph` fields (``boxes``,
    ``labels``, ``scores``, ``object_logits``, ``pairs``, ``predicates``,
    ``predicate_scores``, ``triple_scores``), ``objects`` (PredCls, SGCls: indices of the kept
    objects in the image's annotations; SGDet: ``-1`` for every detection), and the
    ``classes`` and ``predicate_names``. Class ``0`` marks an SGDet object the class NMS left
    without a class (as in the legacy code). Boxes are le90 ``(cx, cy, w, h, angle)`` or
    ``(x1, y1, x2, y2)``, following the checkpoint's box type; the ground truth of a
    horizontal-box model is the box enclosing each annotated polygon.

    Args:
        checkpoint: eosgg scene graph checkpoint.
        dataset_root: STAR root.
        annotations: Annotation cache.
        image: Image file names.
        split: Split whose images are all predicted.
        skip_existing: Skip images with an existing output file (to resume a long run).
        output: Output folder.
        device: Torch device.
        gt_filter: Prune SGCls and horizontal-box SGDet pairs with ground-truth classes.
        min_side: Smallest box side kept.
        top: Triplets printed per image.
        tf32: Allow TF32 in cuDNN convolutions and CUDA matmuls.

    Raises:
        typer.Exit: If no image is given or an image is not in the annotation cache.
    """
    _, images = read_cache(annotations)
    by_name = {Path(im.file_name).name: im for im in images if im.file_name}
    names = list(image or [])
    missing = [name for name in names if name not in by_name]
    if missing:
        typer.echo(f"not in the annotation cache: {', '.join(missing)}", err=True)
        raise typer.Exit(code=1)
    if split is not None:
        names += [n for n, im in sorted(by_name.items()) if im.split == split and n not in names]
    if not names:
        typer.echo("give at least one --image or a --split with images", err=True)
        raise typer.Exit(code=1)
    if skip_existing:
        names = [n for n in names if not (output / f"{Path(n).stem}.pt").exists()]
    model, classes, predicate_names = load_sgg(checkpoint)
    model = model.to(device)
    output.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = None
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        for name in names:
            record = by_name[name]
            graph, objects = _predict_one(model, dataset_root, record, gt_filter, min_side)
            target = output / f"{Path(name).stem}.pt"
            torch.save(
                {
                    "image": name,
                    "objects": objects,
                    **{k: v.cpu() for k, v in vars(graph).items()},
                    "classes": classes,
                    "predicate_names": predicate_names,
                },
                target,
            )
            kind = "detections" if model.task == "sgdet" else "objects"
            typer.echo(f"{name}: {len(objects)} {kind}, {len(graph.pairs)} pairs -> {target}")
            names = ["background", *classes]
            for (s, o), p, score in zip(
                graph.pairs[:top].tolist(),
                graph.predicates[:top].tolist(),
                graph.triple_scores[:top].tolist(),
                strict=True,
            ):
                subject, obj = names[graph.labels[s]], names[graph.labels[o]]
                typer.echo(f"  {score:.3f}  {subject}#{s} {predicate_names[p - 1]} {obj}#{o}")
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous


@app.command(
    help=(
        "Score the scene graphs written by 'eosgg sgg predict' against the annotations with the "
        "STAR metrics: MR@K, mMR@K and HMR@K (graph-constrained, IoU >= 0.5 for both boxes). "
        "Ground-truth boxes take the box type of the predictions. Images without ground-truth "
        "relations or predicted pairs are skipped, as in the legacy evaluation."
    )
)
def evaluate(
    predictions: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Folder of predicted .pt files."),
    ],
    annotations: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="eosgg annotation cache (.h5)."),
    ],
    split: Annotated[
        Split | None,
        typer.Option(help="Require a prediction for every image of this split, and only those."),
    ] = None,
    k: Annotated[
        list[int] | None,
        typer.Option("--k", help="Cut-off K (repeatable; default 1000, 1500, 2000)."),
    ] = None,
    iou_threshold: Annotated[
        float, typer.Option(help="Smallest IoU of a matching subject and object box.")
    ] = 0.5,
    pixel_offset: Annotated[
        float,
        typer.Option(
            help="Add this to x2 and y2 of horizontal boxes before the IoU; 1 reproduces the "
            "legacy x2 - x1 + 1 widths (only SGDet results change)."
        ),
    ] = 0.0,
    output: Annotated[
        Path | None, typer.Option(dir_okay=False, help="Also write the metrics to this JSON file.")
    ] = None,
    per_predicate: Annotated[
        bool, typer.Option(help="Print the mean recall of each predicate at the largest K.")
    ] = False,
) -> None:
    """Evaluate predicted scene graphs.

    Args:
        predictions: Folder of ``<image stem>.pt`` files from ``predict``.
        annotations: Annotation cache.
        split: Split that the predictions must cover exactly.
        k: Cut-offs.
        iou_threshold: Box IoU threshold.
        pixel_offset: Legacy horizontal-box width offset.
        output: JSON file for the metrics.
        per_predicate: Print the per-predicate mean recall.

    Raises:
        typer.Exit: If there is no prediction, a prediction's image is not annotated, or
            ``split`` is given and the predictions do not cover it exactly.
    """
    vocab, images = read_cache(annotations)
    by_stem = {Path(im.file_name).stem: im for im in images if im.file_name}
    files = sorted(predictions.glob("*.pt"))
    unknown = [f.name for f in files if f.stem not in by_stem]
    if not files or unknown:
        message = f"not annotated: {', '.join(unknown)}" if unknown else "no .pt files found"
        typer.echo(message, err=True)
        raise typer.Exit(code=1)
    if split is not None:
        expected = {stem for stem, im in by_stem.items() if im.split == split}
        found = {f.stem for f in files}
        if found != expected:
            typer.echo(
                f"the predictions do not cover the {split} split: {len(expected - found)} "
                f"missing, {len(found - expected)} from other splits",
                err=True,
            )
            raise typer.Exit(code=1)
    evaluator = SceneGraphEvaluator(
        vocab.num_predicates,
        ks=tuple(k) if k else DEFAULT_KS,
        iou_threshold=iou_threshold,
        pixel_offset=pixel_offset,
    )
    for path in files:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        record = by_stem[path.stem]
        box_type: BoxType = "obb" if graph["boxes"].shape[-1] == 5 else "hbb"
        evaluator.update(
            graph["boxes"],
            graph["labels"],
            graph["pairs"],
            graph["predicates"],
            _ground_truth_boxes(record, box_type),
            torch.from_numpy(record.labels),
            torch.from_numpy(record.relations),
        )
    metrics = evaluator.compute()
    typer.echo(metrics.summary())
    if per_predicate:
        last = metrics.ks[-1]
        for name, value in zip(vocab.predicates[1:], metrics.predicate_recall[last], strict=True):
            typer.echo(f"  {100 * value:6.2f}  {name}")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "ks": list(metrics.ks),
            "recall": metrics.recall,
            "mean_recall": metrics.mean_recall,
            "harmonic_recall": metrics.harmonic_recall,
            "predicate_recall": {
                str(cut): dict(zip(vocab.predicates[1:], values, strict=True))
                for cut, values in metrics.predicate_recall.items()
            },
            "num_images": metrics.num_images,
            "num_skipped": metrics.num_skipped,
            "iou_threshold": iou_threshold,
            "pixel_offset": pixel_offset,
        }
        output.write_text(json.dumps(result, indent=2) + "\n")
        typer.echo(f"wrote {output}")


def _predict_one(
    model: SceneGraphGenerator,
    dataset_root: Path,
    record: StarImage,
    gt_filter: bool,
    min_side: float,
) -> tuple[SceneGraph, torch.Tensor]:
    """Predict the scene graph of one annotated image.

    Args:
        model: Scene graph generator.
        dataset_root: STAR root.
        record: The image's annotations.
        gt_filter: Prune SGCls and horizontal-box SGDet pairs with ground-truth classes.
        min_side: Smallest box side kept.

    Returns:
        ``(scene graph, (N,) int64 indices of the kept objects)``; in SGDet the indices are
        ``-1`` (detections are not annotations).
    """
    with Image.open(dataset_root / record.file_name) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
    boxes = _ground_truth_boxes(record, model.box_type)
    labels = torch.from_numpy(record.labels)
    if model.task == "sgdet":
        matched = gt_filter and model.box_type == "hbb"
        detected: SceneGraph = model(pixels, boxes, labels) if matched else model(pixels)
        return detected, torch.full((len(detected.boxes),), -1, dtype=torch.int64)
    short_side = boxes[:, 3] if boxes.shape[1] == 5 else (boxes[:, 2:] - boxes[:, :2]).amin(1)
    objects = (short_side >= min_side).nonzero().flatten()
    boxes, labels = boxes[objects], labels[objects]
    graph: SceneGraph = model(
        pixels,
        boxes,
        labels if model.task == "predcls" else None,
        labels if gt_filter else None,
    )
    return graph, objects


def _ground_truth_boxes(record: StarImage, box_type: BoxType) -> torch.Tensor:
    """Ground-truth boxes of an image in a model's box type.

    Args:
        record: The image's annotations.
        box_type: ``"obb"`` or ``"hbb"``.

    Returns:
        ``(N, 5)`` le90 minimum-area rectangles of the polygons, or ``(N, 4)`` boxes
        ``(x1, y1, x2, y2)`` enclosing them; float32, image pixels.
    """
    polygons = torch.from_numpy(record.polygons)
    if box_type == "obb":
        return poly2obb_min_area(polygons).float()
    points = polygons.reshape(-1, 4, 2)
    return torch.cat((points.amin(dim=1), points.amax(dim=1)), dim=1).float()
