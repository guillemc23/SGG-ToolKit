"""``eosgg sgg``: convert RPCM checkpoints and generate scene graphs with given boxes."""

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import typer
from PIL import Image

from eosgg.data.star_annotations import StarImage, read_cache
from eosgg.models.convert import load_mmdet_checkpoint
from eosgg.models.relation.head import SceneGraph
from eosgg.models.relation.pairs import allowed_class_pairs
from eosgg.models.sgg import SceneGraphGenerator, load_rpcm_checkpoint, load_sgg, save_sgg
from eosgg.ops.obb import poly2obb_min_area

app = typer.Typer(
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Scene graph generation with given boxes (PredCls, SGCls).",
)

TaskOption = Literal["predcls", "sgcls"]


@app.command(
    help=(
        "Convert a published RPCM checkpoint (LOBB_RPCM_PredCls.pth or LOBB_RPCM_SGCls.pth) "
        "into an eosgg scene graph checkpoint. The semantic filter's allowed class pairs are "
        "read from the annotation cache's training split."
    )
)
def convert(
    checkpoint: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="mmrotate RPCM .pth file.")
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
        task: ``predcls`` or ``sgcls``.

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
        f"wrote {output} ({task}, {len(classes)} classes, {len(vocab.predicates) - 1} "
        f"predicates, {int(allowed.sum())} allowed class pairs)"
    )


@app.command(
    help=(
        "Generate the scene graphs of annotated images: their ground-truth boxes (and, for "
        "PredCls, classes) come from the annotation cache. Writes one .pt file per image."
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
    image: Annotated[list[str], typer.Option(help="Image file name, e.g. 0701.png (repeatable).")],
    output: Annotated[Path, typer.Option(help="Folder for one scene graph file per image.")] = Path(
        "outputs/scene_graphs"
    ),
    device: Annotated[str, typer.Option(help="Torch device, e.g. 'cuda' or 'cpu'.")] = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
    gt_filter: Annotated[
        bool,
        typer.Option(
            help="SGCls: prune pairs with the ground-truth classes, as the legacy evaluation "
            "did, instead of the predicted ones. No effect in PredCls."
        ),
    ] = True,
    min_side: Annotated[
        float,
        typer.Option(
            help="Drop objects whose box has a side shorter than this (the legacy loader "
            "dropped sides under 2 pixels); 0 keeps every object."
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
    ``predicate_scores``, ``triple_scores``), ``objects`` (indices of the kept objects in the
    image's annotations), and the ``classes`` and ``predicate_names``.

    Args:
        checkpoint: eosgg scene graph checkpoint.
        dataset_root: STAR root.
        annotations: Annotation cache.
        image: Image file names.
        output: Output folder.
        device: Torch device.
        gt_filter: Prune SGCls pairs with the ground-truth classes.
        min_side: Smallest box side kept.
        top: Triplets printed per image.
        tf32: Allow TF32 in cuDNN convolutions and CUDA matmuls.

    Raises:
        typer.Exit: If an image is not in the annotation cache.
    """
    _, images = read_cache(annotations)
    by_name = {Path(im.file_name).name: im for im in images if im.file_name}
    missing = [name for name in image if name not in by_name]
    if missing:
        typer.echo(f"not in the annotation cache: {', '.join(missing)}", err=True)
        raise typer.Exit(code=1)
    model, classes, predicate_names = load_sgg(checkpoint)
    model = model.to(device)
    output.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = None
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        for name in image:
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
            typer.echo(f"{name}: {len(objects)} objects, {len(graph.pairs)} pairs -> {target}")
            for (s, o), p, score in zip(
                graph.pairs[:top].tolist(),
                graph.predicates[:top].tolist(),
                graph.triple_scores[:top].tolist(),
                strict=True,
            ):
                subject, obj = classes[graph.labels[s] - 1], classes[graph.labels[o] - 1]
                typer.echo(f"  {score:.3f}  {subject}#{s} {predicate_names[p - 1]} {obj}#{o}")
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous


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
        gt_filter: Prune SGCls pairs with the ground-truth classes.
        min_side: Smallest box side kept.

    Returns:
        ``(scene graph, (N,) int64 indices of the kept objects)``.
    """
    with Image.open(dataset_root / record.file_name) as im:
        pixels = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
    boxes = poly2obb_min_area(torch.from_numpy(record.polygons)).float()
    labels = torch.from_numpy(record.labels)
    objects = (boxes[:, 3] >= min_side).nonzero().flatten()
    boxes, labels = boxes[objects], labels[objects]
    graph: SceneGraph = model(
        pixels,
        boxes,
        labels if model.task == "predcls" else None,
        labels if gt_filter else None,
    )
    return graph, objects
