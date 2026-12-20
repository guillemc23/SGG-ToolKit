import math

import pytest
import torch

from eosgg.ops.obb import obb2corners
from eosgg.structures import BoxList
from eosgg.structures.box_list import boxlist_iou, boxlist_nms, cat_boxlists, remove_small_boxes

SIZE = (100, 80)


def _hbb() -> BoxList:
    boxes = torch.tensor([[10.0, 10.0, 30.0, 20.0], [50.0, 40.0, 90.0, 70.0], [0.0, 0.0, 5.0, 5.0]])
    bl = BoxList(boxes, SIZE)
    bl.add_field("labels", torch.tensor([1, 2, 3]))
    bl.add_field("scores", torch.tensor([0.9, 0.5, 0.7]))
    return bl


def _obb() -> BoxList:
    boxes = torch.tensor(
        [[20.0, 15.0, 20.0, 10.0, 0.3], [70.0, 55.0, 40.0, 30.0, -1.0], [3.0, 3.0, 6.0, 2.0, 0.0]],
        dtype=torch.float64,
    )
    bl = BoxList(boxes, SIZE, mode="xywha")
    bl.add_field("labels", torch.tensor([1, 2, 3]))
    bl.add_field("scores", torch.tensor([0.9, 0.5, 0.7]))
    return bl


def _corner_sets_match(a: torch.Tensor, b: torch.Tensor) -> bool:
    dists = torch.cdist(obb2corners(a), obb2corners(b))
    return bool(torch.all(dists.min(dim=-1).values < 1e-6))


def test_construction_validates_shape_and_mode() -> None:
    with pytest.raises(ValueError, match="shape"):
        BoxList(torch.zeros(3, 5), SIZE, mode="xyxy")
    with pytest.raises(ValueError, match="shape"):
        BoxList(torch.zeros(3, 4), SIZE, mode="xywha")
    with pytest.raises(ValueError, match="mode"):
        BoxList(torch.zeros(3, 4), SIZE, mode="cxcywh")  # type: ignore[arg-type]


def test_fields() -> None:
    bl = _hbb()
    assert bl.fields() == ["labels", "scores"]
    assert bl.has_field("labels") and not bl.has_field("masks")
    with pytest.raises(ValueError, match="first dimension"):
        bl.add_field("bad", torch.zeros(2))
    subset = bl.copy_with_fields("labels")
    assert subset.fields() == ["labels"]
    assert bl.copy_with_fields(["labels", "missing"], skip_missing=True).fields() == ["labels"]
    with pytest.raises(KeyError):
        bl.copy_with_fields("missing")


def test_hbb_mode_round_trip_and_area() -> None:
    bl = _hbb()
    xywh = bl.convert("xywh")
    torch.testing.assert_close(xywh.boxes[0], torch.tensor([10.0, 10.0, 20.0, 10.0]))
    torch.testing.assert_close(xywh.convert("xyxy").boxes, bl.boxes)
    torch.testing.assert_close(bl.area(), xywh.area())
    torch.testing.assert_close(bl.area(), torch.tensor([200.0, 1200.0, 25.0]))
    assert xywh.fields() == bl.fields()


def test_hbb_to_obb_and_back() -> None:
    bl = _hbb()
    obb = bl.convert("xywha")
    assert obb.is_oriented
    torch.testing.assert_close(obb.convert("xyxy").boxes, bl.boxes)
    torch.testing.assert_close(obb.area(), bl.area())


def test_resize() -> None:
    bl = _hbb().resize((200, 40))
    assert bl.size == (200, 40)
    torch.testing.assert_close(bl.boxes[0], torch.tensor([20.0, 5.0, 60.0, 10.0]))
    obb = _obb()
    doubled = obb.resize((200, 160))
    expected = obb.boxes.clone()
    expected[:, :4] *= 2
    torch.testing.assert_close(doubled.boxes, expected)


def test_flip_hbb() -> None:
    bl = _hbb()
    flipped = bl.flip("horizontal")
    torch.testing.assert_close(flipped.boxes[0], torch.tensor([70.0, 10.0, 90.0, 20.0]))
    torch.testing.assert_close(flipped.flip("horizontal").boxes, bl.boxes)
    torch.testing.assert_close(bl.flip("vertical").flip("vertical").boxes, bl.boxes)
    torch.testing.assert_close(
        bl.convert("xywh").flip("vertical").convert("xyxy").boxes, bl.flip("vertical").boxes
    )


@pytest.mark.parametrize("method", ["horizontal", "vertical"])
def test_flip_obb_mirrors_corners(method: str) -> None:
    bl = _obb()
    flipped = bl.flip(method)  # type: ignore[arg-type]
    corners = obb2corners(bl.boxes)
    if method == "horizontal":
        corners[..., 0] = SIZE[0] - corners[..., 0]
    else:
        corners[..., 1] = SIZE[1] - corners[..., 1]
    dists = torch.cdist(obb2corners(flipped.boxes), corners)
    assert torch.all(dists.min(dim=-1).values < 1e-9)
    assert torch.all(flipped.boxes[:, 4] >= -math.pi / 2)
    assert torch.all(flipped.boxes[:, 4] < math.pi / 2)
    assert _corner_sets_match(flipped.flip(method).boxes, bl.boxes)  # type: ignore[arg-type]


def test_clip_to_image() -> None:
    boxes = torch.tensor([[-5.0, -5.0, 10.0, 10.0], [95.0, 70.0, 120.0, 90.0], [110.0, 0, 120, 5]])
    bl = BoxList(boxes, SIZE)
    clipped = bl.clip_to_image()
    torch.testing.assert_close(
        clipped.boxes, torch.tensor([[0.0, 0.0, 10.0, 10.0], [95.0, 70.0, 100.0, 80.0]])
    )
    assert len(bl.clip_to_image(remove_empty=False)) == 3
    obb = BoxList(
        torch.tensor([[50.0, 40.0, 10.0, 5.0, 0.1], [150.0, 40.0, 10.0, 5.0, 0.1]]),
        SIZE,
        mode="xywha",
    )
    assert len(obb.clip_to_image()) == 1
    torch.testing.assert_close(obb.clip_to_image(remove_empty=False).boxes, obb.boxes)


def test_indexing_keeps_fields_aligned() -> None:
    bl = _hbb()
    masked = bl[torch.tensor([True, False, True])]
    assert len(masked) == 2
    assert masked.get_field("labels").tolist() == [1, 3]
    assert bl[1].get_field("labels").tolist() == [2]
    assert bl[-1].get_field("labels").tolist() == [3]
    assert bl[[2, 0]].get_field("labels").tolist() == [3, 1]


def test_cat_and_iou() -> None:
    bl = _hbb()
    cat = cat_boxlists([bl, bl[0]])
    assert len(cat) == 4 and cat.get_field("labels").tolist() == [1, 2, 3, 1]
    iou = boxlist_iou(bl, bl)
    torch.testing.assert_close(iou.diagonal(), torch.ones(3))
    obb_iou = boxlist_iou(_obb(), _obb())
    torch.testing.assert_close(obb_iou.diagonal(), torch.ones(3, dtype=torch.float64))
    with pytest.raises(ValueError, match="oriented"):
        boxlist_iou(bl, _obb())
    with pytest.raises(ValueError, match="mode"):
        cat_boxlists([bl, bl.convert("xywh")])
    with pytest.raises(ValueError, match="empty"):
        cat_boxlists([])


@pytest.mark.parametrize("oriented", [False, True])
def test_nms(oriented: bool) -> None:
    boxes = torch.tensor([[10.0, 10.0, 30.0, 30.0], [11.0, 11.0, 31.0, 31.0], [50, 50, 60, 60]])
    bl = BoxList(boxes, SIZE)
    bl.add_field("scores", torch.tensor([0.6, 0.9, 0.5]))
    bl.add_field("labels", torch.tensor([0, 1, 0]))
    if oriented:
        bl = bl.convert("xywha")
    assert boxlist_nms(bl, 0.5).get_field("scores").tolist() == pytest.approx([0.9, 0.5])
    per_class = boxlist_nms(bl, 0.5, label_field="labels")
    assert per_class.get_field("scores").tolist() == pytest.approx([0.9, 0.6, 0.5])
    assert len(boxlist_nms(bl, 0.5, max_proposals=1)) == 1


def test_remove_small_boxes_and_to() -> None:
    assert remove_small_boxes(_hbb(), 6).get_field("labels").tolist() == [1, 2]
    assert remove_small_boxes(_obb(), 6).get_field("labels").tolist() == [1, 2]
    moved = _hbb().to("cpu")
    assert moved.fields() == ["labels", "scores"]
    assert "num_boxes=3" in repr(moved)
