from pathlib import Path

import numpy as np
import pytest
from tests.data.conftest import MiniStar

from eosgg.data.star_annotations import (
    Vocabulary,
    load_star_annotations,
    read_cache,
    read_official_split,
    write_cache,
)


def test_vocabulary_from_dicts() -> None:
    vocab = Vocabulary.from_dicts({"label_to_idx": {"b": 2, "a": 1}, "predicate_to_idx": {"on": 1}})
    assert vocab.classes == ("__background__", "a", "b")
    assert vocab.num_classes == 2
    assert vocab.num_predicates == 1
    assert vocab.class_index("b") == 2
    assert vocab.predicate_index("on") == 1
    with pytest.raises(KeyError):
        vocab.class_index("__background__")
    with pytest.raises(KeyError):
        vocab.predicate_index("under")


def test_vocabulary_rejects_gaps() -> None:
    with pytest.raises(ValueError, match=r"exactly 1\.\.2"):
        Vocabulary.from_dicts({"label_to_idx": {"a": 1, "b": 3}, "predicate_to_idx": {}})


def test_official_split(mini_star: MiniStar) -> None:
    split = read_official_split(mini_star.dataset_root)
    assert {k: v[0] for k, v in split.items()} == {0: "train", 1: "val", 2: "test"}
    assert split[1][1] == "STAR-object/val/valimg正确/0001.png"


def test_official_split_missing_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_official_split(tmp_path)


@pytest.mark.parametrize("source", ["dir", "zip"])
def test_load_annotations(mini_star: MiniStar, source: str) -> None:
    ann = mini_star.annotations_zip if source == "zip" else mini_star.annotations_dir
    vocab, images = load_star_annotations(ann, mini_star.dataset_root)
    assert vocab.classes[1:] == ("ship", "dock", "car")
    assert [im.image_id for im in images] == [0, 1, 2]
    first = images[0]
    assert (first.width, first.height, first.split) == (64, 48, "train")
    assert first.polygons.shape == (3, 8)
    assert first.polygons.dtype == np.float64
    assert first.labels.tolist() == [1, 2, 3]
    # The duplicate and the self relation are dropped; indices are local to the image.
    assert first.relations.tolist() == [[0, 1, 1], [2, 1, 3]]
    assert images[2].relations.shape == (0, 3)


def test_load_annotations_keep_everything(mini_star: MiniStar) -> None:
    _, images = load_star_annotations(
        mini_star.annotations_dir,
        mini_star.dataset_root,
        drop_duplicate_relations=False,
        drop_self_relations=False,
    )
    assert len(images[0].relations) == 4


def test_cache_round_trip(mini_star: MiniStar, tmp_path: Path) -> None:
    vocab, images = load_star_annotations(mini_star.annotations_dir, mini_star.dataset_root)
    path = tmp_path / "cache" / "star_sgg.h5"
    write_cache(vocab, images, path)
    vocab2, images2 = read_cache(path)
    assert vocab2 == vocab
    assert len(images2) == len(images)
    for a, b in zip(images, images2, strict=True):
        assert (a.image_id, a.width, a.height, a.split, a.file_name) == (
            b.image_id,
            b.width,
            b.height,
            b.split,
            b.file_name,
        )
        np.testing.assert_array_equal(a.polygons, b.polygons)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.relations, b.relations)
