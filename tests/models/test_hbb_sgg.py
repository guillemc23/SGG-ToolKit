"""Scene graph generation with a horizontal-box (Faster R-CNN) HOD-Net."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from eosgg.models.backbones.swin import SwinConfig
from eosgg.models.detectors.faster_rcnn import FasterRCNN, FasterRCNNConfig
from eosgg.models.detectors.hodnet import HBB_HODNET, HODNet
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN, OrientedRCNNConfig
from eosgg.models.detectors.roi_head import Detections
from eosgg.models.relation.head import RelationHead, RelationHeadConfig
from eosgg.models.relation.rpcm import RPCMConfig, Task
from eosgg.models.sgg import SceneGraphGenerator, load_sgg, rescale, save_sgg

BACKBONE = SwinConfig(embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 1, 1, 1), window_size=4)
RPCM = RPCMConfig(feature_dim=16, hidden_dim=8, embed_dim=6, word_dim=5, mlp_dim=8)


def _tiny(task: Task, max_pairs: int = 4) -> SceneGraphGenerator:
    torch.manual_seed(0)
    config = FasterRCNNConfig(backbone=BACKBONE, fpn_channels=8, roi_fc_channels=16)
    detector = FasterRCNN(config).eval()
    coarse = FasterRCNN(config).eval() if task == "sgdet" else None
    head = RelationHeadConfig(rpcm=RPCM, roi_channels=8, box_type="hbb").for_task(task)
    head = replace(head, max_pairs=max_pairs)
    return SceneGraphGenerator(
        detector, RelationHead(head), image_scale=64, coarse=coarse, size_divisor=32
    ).eval()


def _scene() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    image = torch.randint(0, 256, (3, 96, 128), generator=gen, dtype=torch.uint8)
    boxes = torch.tensor(
        [
            [8.0, 25.0, 32.0, 35.0],
            [55.0, 34.0, 85.0, 46.0],
            [92.0, 62.0, 108.0, 78.0],
            [30.0, 76.0, 50.0, 84.0],
        ]
    )
    return image, boxes, torch.tensor([1, 5, 9, 1])


def test_rescale_horizontal_boxes_per_axis_and_clip() -> None:
    boxes = torch.tensor([[10.0, 20.0, 499.0, 332.0], [-4.0, 0.0, 20.0, 340.0]])
    resized, scaled = rescale(torch.zeros(3, 333, 500), boxes, scale=100)
    assert resized.shape == (3, 67, 100)
    factors = torch.tensor([100 / 500, 67 / 333] * 2, dtype=torch.float32)
    torch.testing.assert_close(scaled[0], boxes[0] * factors)
    assert scaled[1].tolist() == pytest.approx([0.0, 0.0, 4.0, 67.0])  # clipped
    _, unclipped = rescale(torch.zeros(3, 333, 500), boxes, scale=100, clip=False)
    torch.testing.assert_close(unclipped, boxes * factors)


@pytest.mark.parametrize("task", ["predcls", "sgcls"])
def test_end_to_end_and_round_trip(task: Task, tmp_path: Path) -> None:
    model = _tiny(task)
    assert model.box_type == "hbb" and model.relation.config.rpcm.gcn_steps == 4
    image, boxes, labels = _scene()
    graph = model(image, boxes, labels if task == "predcls" else None)
    assert torch.equal(graph.boxes, boxes)
    assert graph.pairs.shape == (4, 2)  # PPG budget
    assert (graph.triple_scores[:-1] >= graph.triple_scores[1:]).all()

    path = tmp_path / "sgg.pt"
    save_sgg(model, path, [f"c{i}" for i in range(48)], [f"p{i}" for i in range(58)])
    loaded, _, _ = load_sgg(path)
    assert loaded.box_type == "hbb" and loaded.relation.config.box_type == "hbb"
    again = loaded(image, boxes, labels if task == "predcls" else None)
    assert torch.equal(again.pairs, graph.pairs)
    torch.testing.assert_close(again.predicate_scores, graph.predicate_scores)


def _detections(boxes: torch.Tensor) -> Detections:
    labels = torch.tensor([5, 1, 9, 1])
    scores = torch.tensor([0.9, 0.8, 0.7, 0.05])
    logits = torch.full((4, 49), -2.0)
    logits[torch.arange(4), labels] = 3.0
    per_class = boxes[:, None].repeat(1, 49, 1)
    per_class += torch.arange(49, dtype=torch.float32)[None, :, None] * 0.01
    return Detections(boxes, scores, labels, logits, torch.arange(4), boxes_per_class=per_class)


def test_sgdet_uses_hbb_settings_ground_truth_and_per_class_boxes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _tiny("sgdet", max_pairs=2)
    assert not model.relation.config.semantic_filter
    image, boxes, _ = _scene()
    configs = []

    def detect(self: HODNet, img: torch.Tensor, size_divisor: int = 1) -> Detections:
        configs.append(self.config)
        return _detections(boxes)

    monkeypatch.setattr(HODNet, "detect", detect)
    seen: dict[str, torch.Tensor] = {}
    model.relation.ppg.register_forward_pre_hook(lambda m, a: seen.update(labels=a[1]))
    graph = model(image)
    assert configs == [HBB_HODNET]
    # Three detections pass the 0.3 threshold, listed class by class (1, 5, 9); PPG keeps 2 of
    # their 6 pairs, reading the predicted classes without ground truth.
    assert graph.pairs.shape == (2, 2)
    assert torch.equal(seen["labels"], torch.tensor([1, 5, 9]))
    # Each reported box is the detection's box for its final class.
    order = torch.tensor([1, 0, 2])
    per_class = _detections(boxes).boxes_per_class
    assert per_class is not None
    assert torch.equal(graph.boxes, per_class[order, graph.labels])

    # With ground truth, PPG reads the matched classes (0: no match at IoU 0.5).
    gt_boxes = torch.cat((boxes[:1], boxes[2:3] + 30))
    model(image, gt_boxes, torch.tensor([7, 3]))
    assert torch.equal(seen["labels"], torch.tensor([0, 7, 0]))

    path = tmp_path / "sgdet.pt"
    save_sgg(model, path, [f"c{i}" for i in range(48)], [f"p{i}" for i in range(58)])
    loaded, _, _ = load_sgg(path)
    assert loaded.coarse is not None and loaded.coarse.box_type == "hbb"


def test_box_types_must_agree() -> None:
    oriented = OrientedRCNN(OrientedRCNNConfig(backbone=BACKBONE, fpn_channels=8))
    head = RelationHead(RelationHeadConfig(rpcm=RPCM, roi_channels=8, box_type="hbb"))
    with pytest.raises(ValueError, match="mix box types"):
        SceneGraphGenerator(oriented, head)
    model = _tiny("predcls")
    with pytest.raises(ValueError, match=r"takes \(N, 4\) boxes"):
        model(torch.zeros(3, 32, 32), torch.zeros(2, 5), torch.ones(2, dtype=torch.int64))
