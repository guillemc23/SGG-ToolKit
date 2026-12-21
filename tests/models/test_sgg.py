"""Tests for the scene graph generator (tiny random weights)."""

from pathlib import Path

import pytest
import torch

from eosgg.models.backbones.swin import SwinConfig
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN, OrientedRCNNConfig
from eosgg.models.relation.head import RelationHead, RelationHeadConfig
from eosgg.models.relation.rpcm import RPCMConfig, Task
from eosgg.models.sgg import SceneGraphGenerator, load_sgg, rescale, save_sgg


def _tiny(task: Task) -> SceneGraphGenerator:
    torch.manual_seed(0)
    backbone = SwinConfig(embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 1, 1, 1), window_size=4)
    detector = OrientedRCNN(
        OrientedRCNNConfig(backbone=backbone, fpn_channels=8, roi_fc_channels=16)
    ).eval()
    rpcm = RPCMConfig(feature_dim=16, hidden_dim=8, embed_dim=6, word_dim=5, mlp_dim=8)
    config = RelationHeadConfig(rpcm=rpcm, roi_channels=8, max_pairs=4).for_task(task)
    return SceneGraphGenerator(detector, RelationHead(config), image_scale=64).eval()


def _scene() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    image = torch.randint(0, 256, (3, 96, 128), generator=gen, dtype=torch.uint8)
    boxes = torch.tensor(
        [
            [20.0, 30.0, 24.0, 10.0, 0.3],
            [70.0, 40.0, 30.0, 12.0, -0.5],
            [100.0, 70.0, 16.0, 16.0, 0.0],
            [40.0, 80.0, 20.0, 8.0, 1.2],
        ]
    )
    return image, boxes, torch.tensor([1, 5, 9, 1])


def test_rescale_like_mmcv() -> None:
    image, boxes, _ = _scene()
    resized, scaled = rescale(image, boxes, scale=64)
    assert resized.shape == (3, 48, 64)  # long side 64, int(96 * 0.5 + 0.5) = 48
    torch.testing.assert_close(scaled[:, :2], boxes[:, :2] * 0.5)
    torch.testing.assert_close(scaled[:, 2:4], boxes[:, 2:4] * 0.5)
    torch.testing.assert_close(scaled[:, 4], boxes[:, 4])
    # Odd sizes: per-axis factors, sides by their geometric mean.
    _, odd = rescale(torch.zeros(3, 333, 500), boxes, scale=100)
    w_scale, h_scale = 100 / 500, 67 / 333
    torch.testing.assert_close(odd[:, 1], boxes[:, 1] * h_scale)
    torch.testing.assert_close(odd[:, 2], boxes[:, 2] * (w_scale * h_scale) ** 0.5)


@pytest.mark.parametrize("task", ["predcls", "sgcls"])
def test_end_to_end_and_round_trip(task: Task, tmp_path: Path) -> None:
    model = _tiny(task)
    image, boxes, labels = _scene()
    graph = model(image, boxes, labels if task == "predcls" else None)
    assert torch.equal(graph.boxes, boxes)
    assert graph.pairs.shape == (4, 2)  # PPG budget
    assert graph.predicate_scores.shape == (4, 59)
    assert (graph.triple_scores[:-1] >= graph.triple_scores[1:]).all()
    if task == "predcls":
        assert torch.equal(graph.labels, labels)

    path = tmp_path / "sgg.pt"
    save_sgg(model, path, [f"c{i}" for i in range(48)], [f"p{i}" for i in range(58)])
    loaded, classes, predicates = load_sgg(path)
    assert loaded.task == task and len(classes) == 48 and predicates[0] == "p0"
    again = loaded(image, boxes, labels if task == "predcls" else None)
    assert torch.equal(again.pairs, graph.pairs)
    torch.testing.assert_close(again.predicate_scores, graph.predicate_scores)


def test_save_checks_names_and_load_checks_format(tmp_path: Path) -> None:
    model = _tiny("predcls")
    with pytest.raises(ValueError, match="names"):
        save_sgg(model, tmp_path / "x.pt", ["a"], ["b"])
    torch.save({"format": "other"}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="not an eosgg scene graph"):
        load_sgg(tmp_path / "other.pt")
