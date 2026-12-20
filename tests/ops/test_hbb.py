import pytest
import torch
from torchvision.ops import box_iou as tv_box_iou

from eosgg.ops.hbb import box_iou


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
