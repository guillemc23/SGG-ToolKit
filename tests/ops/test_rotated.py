import math

import pytest
import torch
from shapely.geometry import Polygon
from torchvision.ops import nms as tv_nms

from eosgg.ops.hbb import box_iou
from eosgg.ops.obb import hbb2obb, obb2corners
from eosgg.ops.rotated import batched_nms_rotated, box_iou_rotated, nms_rotated


def _random_obb(n: int, seed: int, spread: float = 60.0, offset: float = 0.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    centre = torch.rand(n, 2, generator=gen, dtype=torch.float64) * spread + offset
    sides = torch.rand(n, 2, generator=gen, dtype=torch.float64) * 30 + 2
    angle = (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * math.pi
    return torch.cat((centre, sides, angle[:, None]), dim=1)


def _shapely_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = Polygon(obb2corners(a).tolist())
    pb = Polygon(obb2corners(b).tolist())
    inter = float(pa.intersection(pb).area)
    return inter / (float(pa.area) + float(pb.area) - inter)


def _reference_greedy_nms(boxes: torch.Tensor, scores: torch.Tensor, thr: float) -> list[int]:
    order = torch.sort(scores, descending=True, stable=True).indices.tolist()
    iou = box_iou_rotated(boxes, boxes)
    keep: list[int] = []
    for i in order:
        if all(iou[i, k] <= thr for k in keep):
            keep.append(i)
    return keep


def test_iou_matches_shapely() -> None:
    a, b = _random_obb(40, 0), _random_obb(30, 1)
    ours = box_iou_rotated(a, b)
    expected = torch.tensor(
        [[_shapely_iou(a[i], b[j]) for j in range(len(b))] for i in range(len(a))],
        dtype=torch.float64,
    )
    assert (expected > 0).sum() > 50  # the test exercises real overlaps
    torch.testing.assert_close(ours, expected, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize(
    ("box_a", "box_b", "expected"),
    [
        # Identical boxes.
        ([0, 0, 4, 2, 0.3], [0, 0, 4, 2, 0.3], 1.0),
        # Same rectangle written with swapped sides and a quarter-turn.
        ([0, 0, 4, 2, 0.0], [0, 0, 2, 4, math.pi / 2], 1.0),
        # Unit square vs. the same square rotated by 45 degrees: octagon intersection.
        (
            [0, 0, 2, 2, 0.0],
            [0, 0, 2, 2, math.pi / 4],
            (8 * (math.sqrt(2) - 1)) / (8 - 8 * (math.sqrt(2) - 1)),
        ),
        # Disjoint boxes.
        ([0, 0, 2, 2, 0.0], [10, 10, 2, 2, 0.5], 0.0),
        # Touching edges only.
        ([0, 0, 2, 2, 0.0], [2, 0, 2, 2, 0.0], 0.0),
        # Small box fully inside a large one.
        ([0, 0, 1, 1, 0.7], [0, 0, 10, 10, 0.0], 1.0 / 100.0),
    ],
)
def test_iou_special_cases(box_a: list[float], box_b: list[float], expected: float) -> None:
    a = torch.tensor([box_a], dtype=torch.float64)
    b = torch.tensor([box_b], dtype=torch.float64)
    assert box_iou_rotated(a, b).item() == pytest.approx(expected, abs=1e-9)
    assert box_iou_rotated(a, b, aligned=True).item() == pytest.approx(expected, abs=1e-9)


def test_axis_aligned_matches_hbb_iou() -> None:
    gen = torch.Generator().manual_seed(3)
    xy = torch.rand(50, 2, generator=gen, dtype=torch.float64) * 50
    hbb = torch.cat((xy, xy + torch.rand(50, 2, generator=gen, dtype=torch.float64) * 20 + 1), 1)
    torch.testing.assert_close(box_iou_rotated(hbb2obb(hbb), hbb2obb(hbb)), box_iou(hbb, hbb))


def test_aligned_and_iof_modes() -> None:
    a, b = _random_obb(60, 4, spread=20), _random_obb(60, 5, spread=20)
    torch.testing.assert_close(
        box_iou_rotated(a, b, aligned=True), box_iou_rotated(a, b).diagonal()
    )
    iof = box_iou_rotated(a, b, mode="iof")
    inside = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.2]], dtype=torch.float64)
    outer = torch.tensor([[0.0, 0.0, 10.0, 10.0, -0.4]], dtype=torch.float64)
    assert box_iou_rotated(inside, outer, mode="iof").item() == pytest.approx(1.0)
    assert torch.all(iof >= box_iou_rotated(a, b) - 1e-12)


def test_chunking_does_not_change_results() -> None:
    a, b = _random_obb(50, 6, spread=20), _random_obb(40, 7, spread=20)
    torch.testing.assert_close(box_iou_rotated(a, b, chunk_pairs=7), box_iou_rotated(a, b))


def test_float32_precision_on_large_images() -> None:
    a = _random_obb(30, 8, spread=40, offset=30_000.0)
    b = _random_obb(30, 9, spread=40, offset=30_000.0)
    a32, b32 = a.float(), b.float()
    # Reference: exact float64 computation on the same (float32-rounded) inputs.
    ref = box_iou_rotated(a32.double(), b32.double())
    ours = box_iou_rotated(a32, b32)
    torch.testing.assert_close(ours.double(), ref, atol=1e-6, rtol=0)


def test_iou_is_differentiable() -> None:
    a = torch.tensor([[0.0, 0.0, 4.0, 2.0, 0.3], [1.0, 1.0, 3.0, 3.0, -0.2]], dtype=torch.float64)
    b = torch.tensor([[0.5, 0.2, 3.0, 2.5, -0.4], [1.5, 0.5, 2.0, 4.0, 0.9]], dtype=torch.float64)
    a.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: box_iou_rotated(x, b, aligned=True), (a,))


def test_empty_inputs() -> None:
    assert box_iou_rotated(torch.zeros(0, 5), torch.zeros(3, 5)).shape == (0, 3)
    assert box_iou_rotated(torch.zeros(0, 5), torch.zeros(0, 5), aligned=True).shape == (0,)
    assert nms_rotated(torch.zeros(0, 5), torch.zeros(0), 0.5).shape == (0,)


def test_invalid_arguments() -> None:
    boxes = _random_obb(3, 0)
    with pytest.raises(ValueError, match="shape"):
        box_iou_rotated(torch.zeros(3, 4), boxes)
    with pytest.raises(ValueError, match="mode"):
        box_iou_rotated(boxes, boxes, mode="giou")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="aligned"):
        box_iou_rotated(boxes, boxes[:2], aligned=True)
    with pytest.raises(ValueError, match="scores"):
        nms_rotated(boxes, torch.zeros(2), 0.5)


@pytest.mark.parametrize("threshold", [0.1, 0.3, 0.5, 0.7])
def test_nms_matches_reference(threshold: float) -> None:
    boxes = _random_obb(150, 10, spread=80)
    scores = torch.rand(150, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    keep = nms_rotated(boxes, scores, threshold)
    assert keep.tolist() == _reference_greedy_nms(boxes, scores, threshold)
    assert torch.all(scores[keep][:-1] >= scores[keep][1:])


def test_nms_matches_torchvision_for_axis_aligned_boxes() -> None:
    gen = torch.Generator().manual_seed(12)
    xy = torch.rand(200, 2, generator=gen) * 100
    hbb = torch.cat((xy, xy + torch.rand(200, 2, generator=gen) * 30 + 1), 1)
    scores = torch.rand(200, generator=gen)
    assert nms_rotated(hbb2obb(hbb), scores, 0.4).tolist() == tv_nms(hbb, scores, 0.4).tolist()


def test_batched_nms_keeps_categories_apart() -> None:
    box = [10.0, 10.0, 8.0, 4.0, 0.2]
    boxes = torch.tensor([box, box, box])
    scores = torch.tensor([0.9, 0.8, 0.7])
    idxs = torch.tensor([0, 1, 0])
    assert batched_nms_rotated(boxes, scores, idxs, 0.5).tolist() == [0, 1]
    assert nms_rotated(boxes, scores, 0.5).tolist() == [0]


def test_batched_nms_equals_per_class_nms() -> None:
    boxes = _random_obb(120, 13, spread=50)
    gen = torch.Generator().manual_seed(14)
    scores = torch.rand(120, generator=gen, dtype=torch.float64)
    idxs = torch.randint(0, 4, (120,), generator=gen)
    keep = set(batched_nms_rotated(boxes, scores, idxs, 0.3).tolist())
    expected: set[int] = set()
    for c in range(4):
        members = torch.nonzero(idxs == c).flatten()
        expected |= set(members[nms_rotated(boxes[members], scores[members], 0.3)].tolist())
    assert keep == expected


def test_near_duplicate_boxes_have_iou_one() -> None:
    # A thin box and a copy perturbed at float32 noise level. mmcv 1.6 returns 0.67 here and
    # the first eosgg version returned 0.33: true polygon vertices fell just outside the
    # clipping tolerances.
    a = torch.tensor([[148.876984, 230.466537, 98.2224731, 5.96221924, 0.0594724081]])
    b = torch.tensor([[148.876984, 230.466537, 98.2224731, 5.96223116, 0.0594723225]])
    assert box_iou_rotated(a, b).item() == pytest.approx(1.0, abs=1e-5)

    gen = torch.Generator().manual_seed(0)
    n = 3000
    x = torch.cat(
        [
            torch.rand(n, 2, generator=gen) * 500,
            torch.rand(n, 1, generator=gen) * 100 + 1,
            torch.rand(n, 1, generator=gen) * 20 + 1,
            (torch.rand(n, 1, generator=gen) - 0.5) * 3.1,
        ],
        dim=1,
    )
    y = x.clone()
    y[:, 2:4] *= 1 + torch.randn(n, 2, generator=gen) * 1e-6
    y[:, 4] += torch.randn(n, generator=gen) * 1e-6
    y[:, :2] += torch.randn(n, 2, generator=gen) * 1e-5
    ious = box_iou_rotated(x, y, aligned=True)
    assert ious.min().item() > 0.9999
    assert ious.max().item() <= 1.0


def test_degenerate_box_never_suppresses_or_is_suppressed() -> None:
    # A zero-height detection (the coder can produce them) has no area: IoU 0 with everything.
    line = torch.tensor([[1117.96, 1077.99, 4541.77, 0.0, 0.912]])
    small = torch.tensor([[1117.96, 1077.99, 6.0, 4.0, 0.912]])
    assert box_iou_rotated(line, small).item() == 0.0
    boxes = torch.cat([small, line])
    keep = batched_nms_rotated(boxes, torch.tensor([0.9, 0.3]), torch.tensor([4, 4]), 0.1)
    assert keep.tolist() == [0, 1]


def test_same_shape_boxes_with_collinear_edges() -> None:
    """Shifted copies of a box: MMCV 1.6 gets some of these badly wrong (e.g. 0.31 for 0.90)."""
    gen = torch.Generator().manual_seed(3)
    base = _random_obb(500, seed=4, spread=1000.0).float()
    shift = (torch.rand(500, generator=gen) - 0.5) * 0.6  # along the width, up to 30 %
    moved = base.clone()
    moved[:, 0] += shift * base[:, 2] * torch.cos(base[:, 4])
    moved[:, 1] += shift * base[:, 2] * torch.sin(base[:, 4])
    expected = (1 - shift.abs()) / (1 + shift.abs())  # overlap (1 - s) w h, union (1 + s) w h
    ours = box_iou_rotated(base, moved, aligned=True)
    torch.testing.assert_close(ours, expected, atol=2e-4, rtol=0)
