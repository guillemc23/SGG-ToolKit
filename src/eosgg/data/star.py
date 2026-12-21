"""torchgeo-compatible STAR scene-graph datasets.

Two :class:`torchgeo.datasets.NonGeoDataset` subclasses read the annotation cache written by
:func:`eosgg.data.star_annotations.write_cache`:

- :class:`STAR` yields whole images. Some are tens of thousands of pixels wide, so it is meant
  for small images, inspection and full-image evaluation.
- :class:`STARTiles` yields fixed-size sliding-window tiles with the objects and relations that
  fall in each tile. It is what detectors and relation heads train on.

Both return torchgeo sample dicts, so they work with torchgeo's ``collate_fn_detection`` and
datamodules. Keys:

========== ================ ==========================================================
Key        Shape / dtype    Meaning
========== ================ ==========================================================
image      (3, H, W) f32    RGB in [0, 255], as torchgeo's ``DOTA``
bbox_xyxy  (N, 4) f32       enclosing horizontal box (torchgeo key)
bbox       (N, 8) f32       corners of the oriented box (torchgeo ``DOTA`` oriented key)
bbox_xywha (N, 5) f32       le90 oriented box ``(cx, cy, w, h, angle)``, canonical
label      (N,) i64         class index, from 1
relation   (R, 3) i64       ``(subject index, object index, predicate)``, predicate from 1
image_id   () i64           STAR image id
window     (4,) i64         tile window ``(x1, y1, x2, y2)`` in image pixels (tiles only)
truncated  (N,) bool        object only partly inside the tile (tiles only)
========== ================ ==========================================================

Oriented boxes are the minimum-area rectangles of the annotated polygons (ADR-0007).
"""

import multiprocessing
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torchgeo.datasets import NonGeoDataset
from torchgeo.datasets.utils import Sample

from eosgg.data.star_annotations import Split, StarImage, Vocabulary, read_cache
from eosgg.data.tiling import sliding_windows, tile_scene_graph
from eosgg.ops.obb import obb2hbb, obb2poly, poly2obb_min_area

__all__ = [
    "STAR",
    "STARTiles",
    "boxes_sample",
    "export_tiles",
    "ground_truth_boxes",
    "load_rgb",
    "tile_file_name",
]

Transform = Callable[[Sample], Sample]


@contextmanager
def _no_pixel_limit() -> Iterator[None]:
    """Lift Pillow's decompression-bomb guard while opening one (trusted, very large) image.

    Yields:
        Nothing; the previous limit is restored on exit.
    """
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        yield
    finally:
        Image.MAX_IMAGE_PIXELS = previous


def load_rgb(path: Path, window: tuple[int, int, int, int] | None = None) -> torch.Tensor:
    """Load an image (or a window of it) as a float RGB tensor.

    A window that extends past the image border is zero-padded, so the result always has the
    window's size.

    Args:
        path: Image file.
        window: Optional ``(x1, y1, x2, y2)`` crop in image pixels.

    Returns:
        ``(3, H, W)`` float32 tensor with values in ``[0, 255]``.
    """
    with _no_pixel_limit(), Image.open(path) as image:
        rgb = image.convert("RGB")
        if window is not None:
            rgb = rgb.crop(window)  # Pillow pads out-of-bounds regions with zeros
        array = np.asarray(rgb, dtype=np.uint8)
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float()


def boxes_sample(
    boxes: torch.Tensor, labels: torch.Tensor, relations: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Build the box, label and relation entries of a sample from oriented boxes.

    Args:
        boxes: ``(N, 5)`` le90 OBBs ``(cx, cy, w, h, angle)`` in sample pixels.
        labels: ``(N,)`` class indices.
        relations: ``(R, 3)`` ``(subject, object, predicate)`` rows.

    Returns:
        Dict with ``bbox_xywha``, ``bbox``, ``bbox_xyxy`` (float32), ``label`` and ``relation``
        (int64).
    """
    boxes = boxes.float()
    return {
        "bbox_xywha": boxes,
        "bbox": obb2poly(boxes),
        "bbox_xyxy": obb2hbb(boxes),
        "label": labels.long(),
        "relation": relations.long().reshape(-1, 3),
    }


def ground_truth_boxes(image: StarImage, box_type: Literal["obb", "hbb"]) -> torch.Tensor:
    """Ground-truth boxes of a whole image, as oriented or horizontal boxes.

    The oriented boxes are the polygons' minimum-area rectangles (ADR-0007, the
    :class:`STAR` ``bbox_xywha``). The horizontal boxes enclose the polygons, as the legacy
    horizontal-box models' annotations did; they can be smaller than the ``bbox_xyxy`` of a
    :class:`STAR` sample, which encloses the oriented box.

    Args:
        image: The image's annotations.
        box_type: ``"obb"`` or ``"hbb"``.

    Returns:
        ``(N, 5)`` le90 ``(cx, cy, w, h, angle)`` or ``(N, 4)`` ``(x1, y1, x2, y2)`` boxes,
        float32, image pixels.
    """
    polygons = torch.from_numpy(image.polygons)
    if box_type == "obb":
        return poly2obb_min_area(polygons).float()
    points = polygons.reshape(-1, 4, 2)
    return torch.cat((points.amin(dim=1), points.amax(dim=1)), dim=1).float()


def tile_file_name(image_id: int, window: tuple[int, int, int, int]) -> str:
    """Name of a prepared tile image.

    Args:
        image_id: STAR image id.
        window: ``(x1, y1, x2, y2)`` tile window.

    Returns:
        ``"<image_id:04d>_<x1>_<y1>.png"``.
    """
    return f"{image_id:04d}_{window[0]}_{window[1]}.png"


class _StarBase(NonGeoDataset):
    """Shared set-up of the STAR datasets: annotation cache, split filter and OBB fitting."""

    all_bands = ("R", "G", "B")
    rgb_bands = ("R", "G", "B")

    def __init__(
        self, root: Path, annotations: Path, split: Split, transforms: Transform | None
    ) -> None:
        """Load the annotation cache and keep the images of one split.

        Args:
            root: Image release folder, the one that contains ``STAR-object``.
            annotations: Annotation cache (``.h5``) from ``eosgg data prepare-annotations``.
            split: ``"train"``, ``"val"`` or ``"test"``.
            transforms: Optional function applied to every sample.
        """
        self.root = Path(root)
        self.split = split
        self.transforms = transforms
        self.vocab: Vocabulary
        self.vocab, images = read_cache(Path(annotations))
        self.images: list[StarImage] = [im for im in images if im.split == split]
        self.boxes: list[torch.Tensor] = [
            poly2obb_min_area(torch.from_numpy(im.polygons)) for im in self.images
        ]

    @property
    def classes(self) -> tuple[str, ...]:
        """Class names, background at index 0.

        Returns:
            The class names.
        """
        return self.vocab.classes

    @property
    def predicates(self) -> tuple[str, ...]:
        """Predicate names, background at index 0.

        Returns:
            The predicate names.
        """
        return self.vocab.predicates

    def _finish(self, sample: Sample) -> Sample:
        """Apply the optional transforms.

        Args:
            sample: Sample dict.

        Returns:
            The transformed sample.
        """
        return self.transforms(sample) if self.transforms is not None else sample


class STAR(_StarBase):
    """Whole STAR images with their scene graphs.

    Example:
        >>> ds = STAR(Path("/data/STAR"), Path("star_sgg.h5"), split="val")
        >>> sample = ds[0]
        >>> sample["image"].shape, sample["relation"].shape
    """

    def __init__(
        self,
        root: Path,
        annotations: Path,
        split: Split = "train",
        transforms: Transform | None = None,
        load_image: bool = True,
    ) -> None:
        """Create the dataset.

        Args:
            root: Image release folder, the one that contains ``STAR-object``.
            annotations: Annotation cache (``.h5``) from ``eosgg data prepare-annotations``.
            split: ``"train"``, ``"val"`` or ``"test"``.
            transforms: Optional function applied to every sample.
            load_image: If ``False``, samples have no ``image`` key (annotations only), which
                avoids decoding very large images.
        """
        super().__init__(root, annotations, split, transforms)
        self.load_image = load_image

    def __len__(self) -> int:
        """Number of images in the split.

        Returns:
            The dataset length.
        """
        return len(self.images)

    def __getitem__(self, index: int) -> Sample:
        """Load one image and its scene graph.

        Args:
            index: Position in the split.

        Returns:
            Sample dict (see the module docstring).

        Raises:
            IndexError: If ``index`` is out of range.
        """
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} out of range for {len(self)} images")
        image = self.images[index]
        sample: Sample = boxes_sample(
            self.boxes[index],
            torch.from_numpy(image.labels),
            torch.from_numpy(image.relations),
        )
        sample["image_id"] = torch.tensor(image.image_id)
        if self.load_image:
            sample["image"] = load_rgb(self.root / image.file_name)
        return self._finish(sample)


@dataclass
class _TileEntry:
    """Index entry of one tile.

    Attributes:
        image: Position of the source image in the split.
        window: ``(x1, y1, x2, y2)`` window.
        object_index: ``(n,)`` objects of the source image in the tile.
        truncated: ``(n,)`` partial-object flags.
        relations: ``(r, 3)`` tile-local relations.
    """

    image: int
    window: tuple[int, int, int, int]
    object_index: torch.Tensor
    truncated: torch.Tensor
    relations: torch.Tensor


class STARTiles(_StarBase):
    """Fixed-size sliding-window tiles of STAR images with their scene graphs.

    Tiles are computed from the annotation cache when the dataset is created, so ``size``,
    ``gap`` and the thresholds can change without re-preparing anything. Tile pixels are read
    from ``tile_dir`` (written by ``eosgg data prepare-tiles``) when the file exists, otherwise
    cropped from the source image, which is slow for the largest images.

    Example:
        >>> ds = STARTiles(Path("/data/STAR"), Path("star_sgg.h5"), tile_dir=Path("tiles"))
        >>> loader = DataLoader(ds, batch_size=4, collate_fn=collate_sgg)
    """

    def __init__(
        self,
        root: Path,
        annotations: Path,
        split: Split = "train",
        size: int = 1024,
        gap: int = 200,
        img_rate_thr: float = 0.6,
        iof_thr: float = 0.1,
        skip_empty: bool = False,
        tile_dir: Path | None = None,
        transforms: Transform | None = None,
    ) -> None:
        """Create the dataset and its tile index.

        The defaults (1024 px tiles, 200 px overlap, ``img_rate_thr`` 0.6, ``iof_thr`` 0.1)
        are the legacy toolkit's.

        Args:
            root: Image release folder, the one that contains ``STAR-object``.
            annotations: Annotation cache (``.h5``) from ``eosgg data prepare-annotations``.
            split: ``"train"``, ``"val"`` or ``"test"``.
            size: Tile side in pixels.
            gap: Overlap between neighbouring tiles in pixels.
            img_rate_thr: Minimum fraction of a tile that must lie inside the image.
            iof_thr: Minimum fraction of an object's area inside a tile for it to be kept.
            skip_empty: Drop tiles that contain no object.
            tile_dir: Folder with prepared tiles (``<tile_dir>/<split>/<name>.png``).
            transforms: Optional function applied to every sample.
        """
        super().__init__(root, annotations, split, transforms)
        self.size = size
        self.tile_dir = Path(tile_dir) if tile_dir is not None else None
        self.tiles: list[_TileEntry] = []
        for i, image in enumerate(self.images):
            windows = sliding_windows(image.width, image.height, size, gap, img_rate_thr)
            relations = torch.from_numpy(image.relations)
            for tile in tile_scene_graph(self.boxes[i], relations, windows, iof_thr):
                if skip_empty and tile.object_index.numel() == 0:
                    continue
                x1, y1, x2, y2 = (int(v) for v in tile.window.tolist())
                self.tiles.append(
                    _TileEntry(
                        i, (x1, y1, x2, y2), tile.object_index, tile.truncated, tile.relations
                    )
                )

    def __len__(self) -> int:
        """Number of tiles in the split.

        Returns:
            The dataset length.
        """
        return len(self.tiles)

    def tile_path(self, index: int) -> Path | None:
        """Path of the prepared image of a tile.

        Args:
            index: Tile position.

        Returns:
            ``<tile_dir>/<split>/<name>.png``, or ``None`` when no ``tile_dir`` is set.
        """
        if self.tile_dir is None:
            return None
        entry = self.tiles[index]
        name = tile_file_name(self.images[entry.image].image_id, entry.window)
        return self.tile_dir / self.split / name

    def __getitem__(self, index: int) -> Sample:
        """Load one tile and its scene graph.

        Box coordinates are relative to the tile's top-left corner. Objects that stick out of
        the tile keep their full extent (they are flagged in ``truncated``).

        Args:
            index: Tile position.

        Returns:
            Sample dict (see the module docstring).

        Raises:
            IndexError: If ``index`` is out of range.
        """
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} out of range for {len(self)} tiles")
        entry = self.tiles[index]
        image = self.images[entry.image]
        x1, y1 = entry.window[0], entry.window[1]
        boxes = self.boxes[entry.image][entry.object_index].clone()
        boxes[:, 0] -= x1
        boxes[:, 1] -= y1
        sample: Sample = boxes_sample(
            boxes, torch.from_numpy(image.labels)[entry.object_index], entry.relations
        )
        sample["image_id"] = torch.tensor(image.image_id)
        sample["window"] = torch.tensor(entry.window)
        sample["truncated"] = entry.truncated
        path = self.tile_path(index)
        if path is not None and path.exists():
            sample["image"] = load_rgb(path)
        else:
            sample["image"] = load_rgb(self.root / image.file_name, entry.window)
        return self._finish(sample)


def _export_image(
    source: Path, jobs: list[tuple[tuple[int, int, int, int], Path]], compress_level: int
) -> int:
    """Crop and save the tiles of one source image (runs in a worker process).

    Args:
        source: Source image file.
        jobs: ``(window, output path)`` pairs.
        compress_level: PNG compression level, 0 (none) to 9.

    Returns:
        The number of tiles written.
    """
    with _no_pixel_limit(), Image.open(source) as image:
        rgb = image.convert("RGB")
        for window, path in jobs:
            path.parent.mkdir(parents=True, exist_ok=True)
            rgb.crop(window).save(path, compress_level=compress_level)
    return len(jobs)


def export_tiles(
    dataset: STARTiles,
    overwrite: bool = False,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 1,
    compress_level: int = 1,
) -> int:
    """Write the images of every tile of a dataset to its ``tile_dir``.

    Each source image is decoded once and all its windows are cropped from it. Tiles past the
    image border are zero-padded. Only the dataset's tiles are written, so a dataset built with
    ``skip_empty=True`` exports only tiles with objects.

    Measured on the largest STAR val image (26,176 x 24,832 px, 960 tiles of 1024 px): PNG
    level 1 takes about 50 ms and 1.1 MB per tile, level 6 about 190 ms and 0.96 MB.

    Args:
        dataset: Tile dataset with ``tile_dir`` set.
        overwrite: Rewrite tiles that already exist.
        progress: Optional callback ``(images done, total images)``, called after each image.
        workers: Number of processes; each holds one decoded source image (up to about 2.6 GB
            for the largest STAR images).
        compress_level: PNG compression level, 0 (fastest, largest) to 9.

    Returns:
        The number of tile files written.

    Raises:
        ValueError: If the dataset has no ``tile_dir`` or ``workers`` is below 1.
    """
    if dataset.tile_dir is None:
        raise ValueError("the dataset has no tile_dir to export to")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    by_image: dict[int, list[tuple[tuple[int, int, int, int], Path]]] = {}
    for index, entry in enumerate(dataset.tiles):
        path = dataset.tile_path(index)
        assert path is not None  # tile_dir is set
        jobs = by_image.setdefault(entry.image, [])
        if overwrite or not path.exists():
            jobs.append((entry.window, path))
    tasks = [
        (dataset.root / dataset.images[image].file_name, jobs)
        for image, jobs in sorted(by_image.items())
    ]
    written = 0
    if workers == 1:
        for done, (source, jobs) in enumerate(tasks, start=1):
            written += _export_image(source, jobs, compress_level) if jobs else 0
            if progress is not None:
                progress(done, len(tasks))
        return written
    # spawn, not fork: forking a process that already runs torch threads can deadlock.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [
            pool.submit(_export_image, source, jobs, compress_level)
            for source, jobs in tasks
            if jobs
        ]
        skipped = len(tasks) - len(futures)
        for done, future in enumerate(as_completed(futures), start=skipped + 1):
            written += future.result()
            if progress is not None:
                progress(done, len(tasks))
    return written
