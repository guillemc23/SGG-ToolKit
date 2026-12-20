"""STAR scene-graph annotations: reading the source files and the eosgg HDF5 cache.

The source of truth is the Visual Genome-style JSON set shipped in ``STAR_SGG_Annotation.zip``
(``STAR_objects_v1.json``, ``STAR_relationships_v1.json``, ``STAR_image_data_v1.json`` and
``STAR-SGG-dicts-with-attri.json`` for the class and predicate order). The train / val / test
split comes from the folder layout of the image release (``STAR-object/{split}/``). See
ADR-0007 in the project vault for why the legacy HDF5 and split lists are not used.

Parsing the JSONs takes a while and about 2 GB of memory, so :func:`write_cache` stores the
result once in a compact HDF5 file that :func:`read_cache` loads in about a second.

Conventions:
    - Polygons are ``(N, 8)`` float64 ``(x1, y1, ..., x4, y4)`` in original image pixels.
    - Class and predicate indices start at 1; index 0 is reserved for background.
    - Relations are ``(R, 3)`` int64 ``(subject index, object index, predicate)``, where the
      indices point into the same image's objects.
"""

import json
import logging
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal, get_args

import h5py
import numpy as np
import numpy.typing as npt

__all__ = [
    "CACHE_VERSION",
    "SPLITS",
    "Split",
    "StarImage",
    "Vocabulary",
    "load_star_annotations",
    "read_cache",
    "read_official_split",
    "write_cache",
]

logger = logging.getLogger(__name__)

Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = get_args(Split)
CACHE_VERSION = 1
BACKGROUND = "__background__"

OBJECTS_FILE = "STAR_objects_v1.json"
RELATIONSHIPS_FILE = "STAR_relationships_v1.json"
IMAGES_FILE = "STAR_image_data_v1.json"
DICTS_FILE = "STAR-SGG-dicts-with-attri.json"


@dataclass(frozen=True)
class Vocabulary:
    """Class and predicate names, indexed from 1 with background at index 0.

    Attributes:
        classes: Object class names; ``classes[0]`` is ``"__background__"``.
        predicates: Predicate names; ``predicates[0]`` is ``"__background__"``.
    """

    classes: tuple[str, ...]
    predicates: tuple[str, ...]

    @property
    def num_classes(self) -> int:
        """Number of object classes, background excluded.

        Returns:
            The number of foreground classes (48 for STAR).
        """
        return len(self.classes) - 1

    @property
    def num_predicates(self) -> int:
        """Number of predicates, background excluded.

        Returns:
            The number of foreground predicates (58 for STAR).
        """
        return len(self.predicates) - 1

    def class_index(self, name: str) -> int:
        """Look up the index of an object class.

        Args:
            name: Class name.

        Returns:
            The class index, from 1.

        Raises:
            KeyError: If the class is unknown.
        """
        try:
            return self.classes.index(name, 1)
        except ValueError:
            raise KeyError(f"unknown class {name!r}") from None

    def predicate_index(self, name: str) -> int:
        """Look up the index of a predicate.

        Args:
            name: Predicate name.

        Returns:
            The predicate index, from 1.

        Raises:
            KeyError: If the predicate is unknown.
        """
        try:
            return self.predicates.index(name, 1)
        except ValueError:
            raise KeyError(f"unknown predicate {name!r}") from None

    @classmethod
    def from_dicts(cls, dicts: Mapping[str, Any]) -> "Vocabulary":
        """Build the vocabulary from the legacy ``STAR-SGG-dicts-with-attri.json`` content.

        Using that file keeps the indices identical to the legacy toolkit and its checkpoints.

        Args:
            dicts: Parsed dicts JSON, with ``label_to_idx`` and ``predicate_to_idx`` mappings
                from name to 1-based index.

        Returns:
            The vocabulary.

        Raises:
            ValueError: If the indices are not exactly ``1..n``.
        """
        return cls(
            classes=_ordered_names(dicts["label_to_idx"], "label_to_idx"),
            predicates=_ordered_names(dicts["predicate_to_idx"], "predicate_to_idx"),
        )


@dataclass
class StarImage:
    """Annotations of one STAR image.

    Attributes:
        image_id: STAR image id (also the image file stem, zero-padded to 4 digits).
        width: Image width in pixels.
        height: Image height in pixels.
        split: Official split of the image.
        file_name: Image path relative to the dataset root (the folder holding
            ``STAR-object``), or an empty string if unknown.
        polygons: ``(N, 8)`` float64 polygons in image pixels.
        labels: ``(N,)`` int64 class indices, from 1.
        relations: ``(R, 3)`` int64 ``(subject, object, predicate)`` rows; predicates from 1.
    """

    image_id: int
    width: int
    height: int
    split: Split
    file_name: str
    polygons: npt.NDArray[np.float64]
    labels: npt.NDArray[np.int64]
    relations: npt.NDArray[np.int64]


def _ordered_names(mapping: Mapping[str, int], what: str) -> tuple[str, ...]:
    """Turn a name-to-index mapping into a tuple indexed by position, background first.

    Args:
        mapping: Name to 1-based index.
        what: Mapping name, for error messages.

    Returns:
        ``("__background__", name_1, ..., name_n)``.

    Raises:
        ValueError: If the indices are not exactly ``1..n``.
    """
    by_index = {int(index): name for name, index in mapping.items()}
    if sorted(by_index) != list(range(1, len(mapping) + 1)):
        raise ValueError(f"{what} indices must be exactly 1..{len(mapping)}")
    return (BACKGROUND, *(by_index[i] for i in range(1, len(mapping) + 1)))


def read_official_split(dataset_root: Path) -> dict[int, tuple[Split, str]]:
    """Read the official split from the image release's folder layout.

    The release stores images as ``STAR-object/{split}/<folder>/<id>.png`` where ``<folder>``
    contains ``img`` (for example ``trainimg正确``).

    Args:
        dataset_root: The folder that contains ``STAR-object``.

    Returns:
        Mapping from image id to ``(split, path relative to dataset_root)``.

    Raises:
        FileNotFoundError: If ``dataset_root / "STAR-object"`` does not exist.
        ValueError: If an image id appears in more than one split.
    """
    object_root = dataset_root / "STAR-object"
    if not object_root.is_dir():
        raise FileNotFoundError(f"{object_root} not found")
    result: dict[int, tuple[Split, str]] = {}
    for split in SPLITS:
        for path in sorted((object_root / split).glob("*img*/*.png")):
            image_id = int(path.stem)
            if image_id in result:
                raise ValueError(f"image {image_id} is in both {result[image_id][0]} and {split}")
            result[image_id] = (split, path.relative_to(dataset_root).as_posix())
    return result


@contextmanager
def _open_member(source: Path, name: str) -> Iterator[IO[bytes]]:
    """Open an annotation file from a directory or straight from the zip archive.

    Args:
        source: A directory holding the files, or ``STAR_SGG_Annotation.zip``.
        name: File name inside the directory or archive.

    Yields:
        A binary file object.
    """
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive, archive.open(name) as member:
            yield member
    else:
        with (source / name).open("rb") as file:
            yield file


def _load_json(source: Path, name: str) -> Any:  # noqa: ANN401 (parsed JSON is untyped)
    """Parse one annotation JSON file.

    Args:
        source: A directory holding the files, or ``STAR_SGG_Annotation.zip``.
        name: File name.

    Returns:
        The parsed JSON content.
    """
    logger.info("reading %s from %s", name, source)
    with _open_member(source, name) as file:
        return json.load(file)


def _image_relations(
    relationships: list[dict[str, Any]],
    index_of: Mapping[int, int],
    vocab: Vocabulary,
    drop_duplicates: bool,
    drop_self: bool,
) -> npt.NDArray[np.int64]:
    """Convert one image's relationship entries into an ``(R, 3)`` array.

    Args:
        relationships: The image's ``relationships`` list from ``STAR_relationships_v1.json``.
        index_of: Map from global ``object_id`` to the object's index within the image.
        vocab: Vocabulary for predicate indices.
        drop_duplicates: Keep only the first of identical ``(subject, object, predicate)`` rows.
        drop_self: Drop relations whose subject and object are the same object.

    Returns:
        ``(R, 3)`` int64 ``(subject, object, predicate)`` rows, in file order.

    Raises:
        KeyError: If a relation references an object that is not in the image.
    """
    rows: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for rel in relationships:
        row = (
            index_of[rel["subject"]["object_id"]],
            index_of[rel["object"]["object_id"]],
            vocab.predicate_index(rel["predicate"]),
        )
        if drop_self and row[0] == row[1]:
            continue
        if drop_duplicates:
            if row in seen:
                continue
            seen.add(row)
        rows.append(row)
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3)


def load_star_annotations(
    annotations: Path,
    dataset_root: Path,
    drop_duplicate_relations: bool = True,
    drop_self_relations: bool = True,
) -> tuple[Vocabulary, list[StarImage]]:
    """Read the STAR Visual Genome-style annotation JSONs.

    Args:
        annotations: ``STAR_SGG_Annotation.zip`` or a directory with its extracted files.
        dataset_root: The image release folder that contains ``STAR-object``; gives the split
            and the image paths.
        drop_duplicate_relations: Drop repeated ``(subject, object, predicate)`` triplets
            (516 in STAR v1).
        drop_self_relations: Drop relations from an object to itself (3 in STAR v1).

    Returns:
        The vocabulary and one :class:`StarImage` per image, sorted by image id.

    Raises:
        ValueError: If the files disagree (image ids, missing split, unknown names).
    """
    vocab = Vocabulary.from_dicts(_load_json(annotations, DICTS_FILE))
    image_data = _load_json(annotations, IMAGES_FILE)
    objects = _load_json(annotations, OBJECTS_FILE)
    relationships = _load_json(annotations, RELATIONSHIPS_FILE)
    split_of = read_official_split(dataset_root)

    if not len(image_data) == len(objects) == len(relationships):
        raise ValueError("image, object and relationship files have different lengths")
    images: list[StarImage] = []
    for info, objs, rels in zip(image_data, objects, relationships, strict=True):
        image_id = int(info["image_id"])
        if objs["image_id"] != image_id or rels["image_id"] != image_id:
            raise ValueError(f"image id mismatch at image {image_id}")
        if image_id not in split_of:
            raise ValueError(f"image {image_id} is not in any split folder under {dataset_root}")
        entries = objs["objects"]
        polygons = np.asarray([obj["segmentation"][0] for obj in entries], dtype=np.float64)
        labels = np.asarray(
            [vocab.class_index(_object_name(obj)) for obj in entries], dtype=np.int64
        )
        index_of = {obj["object_id"]: i for i, obj in enumerate(entries)}
        split, file_name = split_of[image_id]
        images.append(
            StarImage(
                image_id=image_id,
                width=int(info["width"]),
                height=int(info["height"]),
                split=split,
                file_name=file_name,
                polygons=polygons.reshape(-1, 8),
                labels=labels,
                relations=_image_relations(
                    rels["relationships"],
                    index_of,
                    vocab,
                    drop_duplicate_relations,
                    drop_self_relations,
                ),
            )
        )
    images.sort(key=lambda image: image.image_id)
    return vocab, images


def _object_name(obj: Mapping[str, Any]) -> str:
    """Read an object's class name (``names`` may be a string or a one-element list).

    Args:
        obj: One entry of an image's ``objects`` list.

    Returns:
        The class name.
    """
    names = obj["names"]
    return str(names if isinstance(names, str) else names[0])


def write_cache(vocab: Vocabulary, images: list[StarImage], path: Path) -> None:
    """Write annotations to the eosgg HDF5 cache.

    Layout: per-image arrays under ``images/`` (with ``obj_start``/``obj_count`` and
    ``rel_start``/``rel_count`` offsets), flat ``objects/polygon``, ``objects/label`` and
    ``relations`` arrays, and the vocabulary as JSON attributes.

    Args:
        vocab: Vocabulary.
        images: Image annotations.
        path: Output ``.h5`` file; parent folders are created.
    """
    obj_count = np.asarray([len(im.labels) for im in images], dtype=np.int64)
    rel_count = np.asarray([len(im.relations) for im in images], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["version"] = CACHE_VERSION
        h5.attrs["classes"] = json.dumps(vocab.classes)
        h5.attrs["predicates"] = json.dumps(vocab.predicates)
        group = h5.create_group("images")
        group["image_id"] = np.asarray([im.image_id for im in images], dtype=np.int64)
        group["width"] = np.asarray([im.width for im in images], dtype=np.int64)
        group["height"] = np.asarray([im.height for im in images], dtype=np.int64)
        group["split"] = np.asarray([SPLITS.index(im.split) for im in images], dtype=np.int8)
        group.create_dataset(
            "file_name", data=[im.file_name for im in images], dtype=h5py.string_dtype()
        )
        group["obj_start"] = np.concatenate(([0], np.cumsum(obj_count)[:-1])).astype(np.int64)
        group["obj_count"] = obj_count
        group["rel_start"] = np.concatenate(([0], np.cumsum(rel_count)[:-1])).astype(np.int64)
        group["rel_count"] = rel_count
        h5["objects/polygon"] = np.concatenate([im.polygons for im in images]).reshape(-1, 8)
        h5["objects/label"] = np.concatenate([im.labels for im in images]).astype(np.int64)
        h5["relations"] = np.concatenate([im.relations for im in images]).reshape(-1, 3)


def read_cache(path: Path) -> tuple[Vocabulary, list[StarImage]]:
    """Read annotations from the eosgg HDF5 cache.

    Args:
        path: File written by :func:`write_cache`.

    Returns:
        The vocabulary and the image annotations, in the stored order.

    Raises:
        ValueError: If the file has a different cache version.
    """
    with h5py.File(path, "r") as h5:
        version = int(h5.attrs["version"])
        if version != CACHE_VERSION:
            raise ValueError(f"{path} has cache version {version}, expected {CACHE_VERSION}")
        vocab = Vocabulary(
            classes=tuple(json.loads(h5.attrs["classes"])),
            predicates=tuple(json.loads(h5.attrs["predicates"])),
        )
        group = h5["images"]
        meta = {key: group[key][()] for key in group if key != "file_name"}
        file_names = [name.decode() for name in group["file_name"][()]]
        polygons = h5["objects/polygon"][()]
        labels = h5["objects/label"][()]
        relations = h5["relations"][()]
    images: list[StarImage] = []
    for i, file_name in enumerate(file_names):
        o0, on = int(meta["obj_start"][i]), int(meta["obj_count"][i])
        r0, rn = int(meta["rel_start"][i]), int(meta["rel_count"][i])
        images.append(
            StarImage(
                image_id=int(meta["image_id"][i]),
                width=int(meta["width"][i]),
                height=int(meta["height"][i]),
                split=SPLITS[int(meta["split"][i])],
                file_name=file_name,
                polygons=polygons[o0 : o0 + on],
                labels=labels[o0 : o0 + on],
                relations=relations[r0 : r0 + rn],
            )
        )
    return vocab, images
