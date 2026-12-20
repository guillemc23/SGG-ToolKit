"""``eosgg data``: prepare the STAR annotations cache and tile images."""

import logging
from pathlib import Path
from typing import Annotated

import typer

from eosgg.data.star import STARTiles, export_tiles
from eosgg.data.star_annotations import SPLITS, Split, load_star_annotations, write_cache

app = typer.Typer(no_args_is_help=True, rich_markup_mode=None, help="Prepare STAR data.")

logger = logging.getLogger(__name__)


@app.command(
    "prepare-annotations",
    help=(
        "Convert the STAR Visual Genome-style annotation JSONs into the eosgg HDF5 cache "
        "that the datasets read."
    ),
)
def prepare_annotations(
    annotations: Annotated[
        Path,
        typer.Argument(
            exists=True, help="STAR_SGG_Annotation.zip, or a folder with its extracted files."
        ),
    ],
    dataset_root: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="Image release folder containing STAR-object."
        ),
    ],
    output: Annotated[Path, typer.Option(help="Cache file to write.")] = Path(
        "data/processed/star_sgg.h5"
    ),
    keep_duplicates: Annotated[
        bool, typer.Option(help="Keep repeated (subject, object, predicate) triplets.")
    ] = False,
    keep_self_relations: Annotated[
        bool, typer.Option(help="Keep relations from an object to itself.")
    ] = False,
) -> None:
    """Build the annotation cache.

    Args:
        annotations: Annotation zip or folder.
        dataset_root: Image release folder.
        output: Output ``.h5`` path.
        keep_duplicates: Keep duplicate triplets.
        keep_self_relations: Keep self relations.
    """
    vocab, images = load_star_annotations(
        annotations,
        dataset_root,
        drop_duplicate_relations=not keep_duplicates,
        drop_self_relations=not keep_self_relations,
    )
    write_cache(vocab, images, output)
    for split in SPLITS:
        subset = [im for im in images if im.split == split]
        typer.echo(
            f"{split}: {len(subset)} images, {sum(len(im.labels) for im in subset)} objects, "
            f"{sum(len(im.relations) for im in subset)} relations"
        )
    typer.echo(f"wrote {output} ({vocab.num_classes} classes, {vocab.num_predicates} predicates)")


@app.command(
    "prepare-tiles",
    help="Crop every sliding-window tile of a split to a PNG file under TILE_DIR/<split>/.",
)
def prepare_tiles(
    dataset_root: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="Image release folder containing STAR-object."
        ),
    ],
    annotations: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Cache from prepare-annotations.")
    ],
    tile_dir: Annotated[Path, typer.Argument(file_okay=False, help="Output folder for tiles.")],
    split: Annotated[
        list[str] | None, typer.Option(help="Split(s) to tile; repeat the option. Default: all.")
    ] = None,
    size: Annotated[int, typer.Option(min=1, help="Tile side in pixels.")] = 1024,
    gap: Annotated[int, typer.Option(min=0, help="Overlap between tiles in pixels.")] = 200,
    img_rate_thr: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Minimum part of a tile inside the image.")
    ] = 0.6,
    skip_empty: Annotated[
        bool,
        typer.Option(
            help="Only write tiles that contain objects (use the same flag in STARTiles)."
        ),
    ] = False,
    workers: Annotated[
        int, typer.Option(min=1, help="Parallel processes (each holds one decoded image).")
    ] = 1,
    compress_level: Annotated[
        int, typer.Option(min=0, max=9, help="PNG compression level (1 is ~4x faster than 6).")
    ] = 1,
    overwrite: Annotated[bool, typer.Option(help="Rewrite existing tiles.")] = False,
) -> None:
    """Write tile images.

    Args:
        dataset_root: Image release folder.
        annotations: Annotation cache.
        tile_dir: Output folder.
        split: Splits to process (all when omitted).
        size: Tile side.
        gap: Tile overlap.
        img_rate_thr: Minimum fraction of a tile inside the image.
        skip_empty: Only write tiles with objects.
        workers: Number of processes.
        compress_level: PNG compression level.
        overwrite: Rewrite existing tiles.

    Raises:
        typer.Exit: If a split name is unknown.
    """
    splits = split or list(SPLITS)
    unknown = [s for s in splits if s not in SPLITS]
    if unknown:
        typer.echo(f"unknown split(s) {unknown}; choose from {list(SPLITS)}", err=True)
        raise typer.Exit(code=2)
    for name in splits:
        dataset = STARTiles(
            dataset_root,
            annotations,
            split=_as_split(name),
            size=size,
            gap=gap,
            img_rate_thr=img_rate_thr,
            skip_empty=skip_empty,
            tile_dir=tile_dir,
        )

        def report(done: int, total: int, name: str = name) -> None:
            """Print progress every 50 images.

            Args:
                done: Images processed.
                total: Images in the split.
                name: Split name.
            """
            if done % 50 == 0 or done == total:
                typer.echo(f"{name}: {done}/{total} images")

        written = export_tiles(
            dataset,
            overwrite=overwrite,
            progress=report,
            workers=workers,
            compress_level=compress_level,
        )
        typer.echo(f"{name}: {len(dataset)} tiles, {written} written to {tile_dir / name}")


def _as_split(name: str) -> Split:
    """Narrow a validated split name to the :data:`Split` type.

    Args:
        name: One of :data:`SPLITS`.

    Returns:
        The same name, typed as a split.

    Raises:
        ValueError: If the name is not a split.
    """
    for split in SPLITS:
        if split == name:
            return split
    raise ValueError(f"unknown split {name!r}")
