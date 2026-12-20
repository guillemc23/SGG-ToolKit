import pytest
import torch
from torchgeo.datamodules.utils import collate_fn_detection

from eosgg.data.collate import collate_sgg


def _sample(n: int, r: int, size: int = 8) -> dict[str, torch.Tensor]:
    return {
        "image": torch.rand(3, size, size),
        "image_id": torch.tensor(n),
        "window": torch.tensor([0, 0, size, size]),
        "bbox_xyxy": torch.rand(n, 4),
        "bbox": torch.rand(n, 8),
        "bbox_xywha": torch.rand(n, 5),
        "label": torch.arange(n),
        "relation": torch.zeros(r, 3, dtype=torch.int64),
        "truncated": torch.zeros(n, dtype=torch.bool),
    }


def test_collate_sgg() -> None:
    batch = [_sample(2, 1), _sample(5, 0), _sample(0, 0)]
    out = collate_sgg(batch)
    assert out["image"].shape == (3, 3, 8, 8)
    assert out["image_id"].tolist() == [2, 5, 0]
    assert out["window"].shape == (3, 4)
    assert [len(b) for b in out["bbox_xywha"]] == [2, 5, 0]
    assert [len(r) for r in out["relation"]] == [1, 0, 0]
    assert len(out["truncated"]) == 3


def test_collate_sgg_matches_torchgeo_on_shared_keys() -> None:
    batch = [_sample(2, 1), _sample(3, 2)]
    ours = collate_sgg(batch)
    theirs = collate_fn_detection(batch)
    assert torch.equal(ours["image"], theirs["image"])
    for a, b in zip(ours["bbox_xyxy"], theirs["bbox_xyxy"], strict=True):
        assert torch.equal(a, b)
    for a, b in zip(ours["label"], theirs["label"], strict=True):
        assert torch.equal(a, b)


def test_collate_sgg_optional_keys() -> None:
    sample = {"image": torch.rand(3, 4, 4), "label": torch.tensor([1])}
    out = collate_sgg([sample])
    assert set(out) == {"image", "label"}


def test_collate_sgg_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        collate_sgg([])
    with pytest.raises(ValueError, match="'image'"):
        collate_sgg([{"label": torch.tensor([1])}])
    with pytest.raises(ValueError, match="different shapes"):
        collate_sgg([_sample(1, 0, 8), _sample(1, 0, 16)])
