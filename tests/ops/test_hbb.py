import pytest
import torch
from torchvision.ops import box_iou as tv_box_iou

from eosgg.ops.hbb import batched_nms_exact, batched_nms_offset, box_iou, nms


def _random_boxes(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=gen) * 100
    wh = torch.rand(n, 2, generator=gen) * 40 + 1
    return torch.cat((xy, xy + wh), dim=1)


def test_pairwise_iou_matches_torchvision() -> None:
    a, b = _random_boxes(30, 0), _random_boxes(20, 1)
    torch.testing.assert_close(box_iou(a, b), tv_box_iou(a, b))


def test_aligned_matches_diagonal() -> None:
    a, b = _random_boxes(25, 2), _random_boxes(25, 3)
    torch.testing.assert_close(box_iou(a, b, aligned=True), box_iou(a, b).diagonal())
    torch.testing.assert_close(
        box_iou(a, b, mode="iof", aligned=True), box_iou(a, b, mode="iof").diagonal()
    )


def test_iof_of_contained_box_is_one() -> None:
    inner = torch.tensor([[2.0, 2.0, 4.0, 4.0]])
    outer = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert box_iou(inner, outer, mode="iof").item() == pytest.approx(1.0)
    assert box_iou(inner, outer).item() == pytest.approx(4.0 / 100.0)


def test_empty_inputs() -> None:
    assert box_iou(torch.zeros(0, 4), _random_boxes(3, 0)).shape == (0, 3)


def test_invalid_arguments() -> None:
    boxes = _random_boxes(3, 0)
    with pytest.raises(ValueError, match="shape"):
        box_iou(torch.zeros(3, 5), boxes)
    with pytest.raises(ValueError, match="mode"):
        box_iou(boxes, boxes, mode="giou")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="aligned"):
        box_iou(boxes, _random_boxes(2, 1), aligned=True)


def _per_class_reference(
    boxes: torch.Tensor, scores: torch.Tensor, idxs: torch.Tensor, thr: float
) -> torch.Tensor:
    keep = []
    for c in idxs.unique():
        members = (idxs == c).nonzero().flatten()
        keep.append(members[nms(boxes[members], scores[members], thr)])
    joined = torch.cat(keep)
    return joined[scores[joined].argsort(descending=True, stable=True)]


@pytest.mark.parametrize("split", [False, True])
def test_batched_nms_offset_matches_per_class_nms(split: bool) -> None:
    boxes = _random_boxes(300, 4)
    gen = torch.Generator().manual_seed(5)
    scores = torch.rand(300, generator=gen)
    idxs = torch.randint(0, 6, (300,), generator=gen)
    keep = batched_nms_offset(boxes, scores, idxs, 0.5, split_threshold=1 if split else 10000)
    torch.testing.assert_close(keep, _per_class_reference(boxes, scores, idxs, 0.5))


def test_batched_nms_exact_keeps_precision_on_large_coordinates() -> None:
    # Two boxes of class 47 near x = 30000: their IoU is 0.5 - 1e-4 so both survive; the
    # offset trick (shift ~1.4e6) rounds the coordinates and can change that.
    a = torch.tensor([[30000.0, 100.0, 30010.0, 110.0]])
    b = a + torch.tensor([[3.3335, 0.0, 3.3335, 0.0]])
    boxes = torch.cat([a, b])
    scores = torch.tensor([0.9, 0.8])
    idxs = torch.tensor([47, 47])
    assert box_iou(a, b).item() < 0.5
    assert batched_nms_exact(boxes, scores, idxs, 0.5).tolist() == [0, 1]


def test_batched_nms_empty() -> None:
    empty = torch.zeros(0, 4)
    none = torch.zeros(0, dtype=torch.int64)
    assert batched_nms_offset(empty, torch.zeros(0), none, 0.5).numel() == 0
    assert batched_nms_exact(empty, torch.zeros(0), none, 0.5).numel() == 0
