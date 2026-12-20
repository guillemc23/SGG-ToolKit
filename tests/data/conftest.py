"""A tiny synthetic STAR release (folder layout, annotation JSONs and PNG images)."""

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

CLASSES = ["ship", "dock", "car"]
PREDICATES = ["parallelly docked at", "over", "parked alongside with"]


@dataclass
class MiniStar:
    """Paths of the synthetic release."""

    dataset_root: Path
    annotations_dir: Path
    annotations_zip: Path


def _rect(x: float, y: float, w: float, h: float) -> list[float]:
    """Axis-aligned rectangle polygon, clockwise from the top-left corner."""
    return [x, y, x + w, y, x + w, y + h, x, y + h]


# image_id -> (split, width, height, objects [(name, polygon)], relations [(s, o, pred)])
IMAGES: dict[
    int, tuple[str, int, int, list[tuple[str, list[float]]], list[tuple[int, int, str]]]
] = {
    0: (
        "train",
        64,
        48,
        [
            ("ship", _rect(4, 4, 20, 8)),
            ("dock", _rect(2, 14, 40, 6)),
            ("car", _rect(50, 30, 6, 4)),
        ],
        [
            (0, 1, "parallelly docked at"),
            (0, 1, "parallelly docked at"),  # duplicate
            (2, 2, "over"),  # self relation
            (2, 1, "parked alongside with"),
        ],
    ),
    1: (
        "val",
        40,
        40,
        [("car", _rect(10, 10, 8, 4)), ("car", _rect(20, 10, 8, 4))],
        [(0, 1, "parked alongside with")],
    ),
    2: (
        "test",
        32,
        36,
        [("ship", [5.0, 5.0, 25.0, 9.0, 23.0, 17.0, 3.0, 13.0])],
        [],
    ),
}


@pytest.fixture(scope="session")
def mini_star(tmp_path_factory: pytest.TempPathFactory) -> MiniStar:
    """Build the synthetic release once per test session."""
    base = tmp_path_factory.mktemp("star")
    root = base / "STAR"
    ann = base / "ann"
    ann.mkdir()
    image_data, objects, relationships = [], [], []
    object_id = 100  # global ids, as in STAR, not starting at 0
    for image_id, (split, width, height, objs, rels) in IMAGES.items():
        folder = root / "STAR-object" / split / f"{split}img正确"
        folder.mkdir(parents=True, exist_ok=True)
        pixels = np.full((height, width, 3), image_id * 40, dtype=np.uint8)
        pixels[0, 0] = (255, 0, 0)
        Image.fromarray(pixels).save(folder / f"{image_id:04d}.png")
        ids = list(range(object_id, object_id + len(objs)))
        object_id += len(objs)
        image_data.append({"image_id": image_id, "width": width, "height": height})
        objects.append(
            {
                "image_id": image_id,
                "objects": [
                    {"object_id": oid, "names": name, "segmentation": [poly], "image_id": image_id}
                    for oid, (name, poly) in zip(ids, objs, strict=True)
                ],
            }
        )
        relationships.append(
            {
                "image_id": image_id,
                "relationships": [
                    {
                        "predicate": pred,
                        "subject": {"object_id": ids[s], "name": objs[s][0]},
                        "object": {"object_id": ids[o], "name": objs[o][0]},
                    }
                    for s, o, pred in rels
                ],
            }
        )
    dicts = {
        "label_to_idx": {name: i + 1 for i, name in enumerate(CLASSES)},
        "predicate_to_idx": {name: i + 1 for i, name in enumerate(PREDICATES)},
    }
    files = {
        "STAR-SGG-dicts-with-attri.json": dicts,
        "STAR_image_data_v1.json": image_data,
        "STAR_objects_v1.json": objects,
        "STAR_relationships_v1.json": relationships,
    }
    zip_path = base / "STAR_SGG_Annotation.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, content in files.items():
            (ann / name).write_text(json.dumps(content))
            archive.writestr(name, json.dumps(content))
    return MiniStar(dataset_root=root, annotations_dir=ann, annotations_zip=zip_path)
