"""CUDA consistency tests: every op gives the same result on GPU as on CPU.

Skipped when no CUDA device is available.
"""

import pytest
import torch

from eosgg.ops.roi_align_rotated import roi_align_rotated
from eosgg.ops.rotated import batched_nms_rotated, box_iou_rotated, nms_rotated

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def _random_obb(gen: torch.Generator, n: int, spread: float = 300.0) -> torch.Tensor:
    """Sample ``(n, 5)`` float32 le90 boxes on the CPU."""
    centres = torch.rand(n, 2, generator=gen) * spread
    sides = torch.rand(n, 2, generator=gen) * 46 + 4
    sides = torch.sort(sides, dim=1, descending=True).values
    angles = (torch.rand(n, 1, generator=gen) - 0.5) * torch.pi
    return torch.cat((centres, sides, angles), dim=1)


@pytest.fixture
def gen() -> torch.Generator:
    """Seeded CPU generator."""
    return torch.Generator().manual_seed(0)


def test_box_iou_rotated_cuda(gen: torch.Generator) -> None:
    a, b = _random_obb(gen, 300), _random_obb(gen, 250)
    cpu = box_iou_rotated(a, b)
    gpu = box_iou_rotated(a.cuda(), b.cuda())
    assert gpu.is_cuda
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-6, rtol=0)


def test_nms_rotated_cuda(gen: torch.Generator) -> None:
    boxes, scores = _random_obb(gen, 400), torch.rand(400, generator=gen)
    labels = torch.randint(0, 5, (400,), generator=gen)
    for thr in (0.1, 0.5):
        assert nms_rotated(boxes.cuda(), scores.cuda(), thr).tolist() == (
            nms_rotated(boxes, scores, thr).tolist()
        )
        assert batched_nms_rotated(boxes.cuda(), scores.cuda(), labels.cuda(), thr).tolist() == (
            batched_nms_rotated(boxes, scores, labels, thr).tolist()
        )


def test_roi_align_rotated_cuda(gen: torch.Generator) -> None:
    features = torch.randn(2, 4, 24, 32, generator=gen)
    obbs = _random_obb(gen, 32, spread=100.0)
    rois = torch.cat((torch.randint(0, 2, (32, 1), generator=gen).float(), obbs), dim=1)
    cpu_feats = features.clone().requires_grad_(True)
    gpu_feats = features.cuda().requires_grad_(True)
    cpu = roi_align_rotated(cpu_feats, rois, (7, 7), 0.25)
    gpu = roi_align_rotated(gpu_feats, rois.cuda(), (7, 7), 0.25)
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-5, rtol=0)
    cpu.sum().backward()
    gpu.sum().backward()
    assert cpu_feats.grad is not None and gpu_feats.grad is not None
    torch.testing.assert_close(gpu_feats.grad.cpu(), cpu_feats.grad, atol=1e-4, rtol=0)
