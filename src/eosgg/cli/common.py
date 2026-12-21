"""Helpers shared by the ``eosgg`` commands."""

from pathlib import Path

import typer

from eosgg.data.star_annotations import Split, StarImage

__all__ = ["annotated_predictions"]


def annotated_predictions(
    predictions: Path, images: list[StarImage], split: Split | None = None
) -> list[tuple[Path, StarImage]]:
    """Pair the ``<image stem>.pt`` files of a folder with their annotated images.

    Args:
        predictions: Folder of prediction files, named after the images.
        images: Annotated images (from the annotation cache).
        split: If given, the files must cover exactly the images of this split.

    Returns:
        ``(file, image)`` pairs, sorted by file name.

    Raises:
        typer.Exit: If there is no file, a file names an image that is not annotated, or the
            files do not cover ``split`` exactly (the reason is printed to stderr).
    """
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
    return [(f, by_stem[f.stem]) for f in files]
