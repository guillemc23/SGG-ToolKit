"""Horizontal anchor grids for region proposal networks.

A port of mmdet 2.x ``AnchorGenerator`` (``center_offset=0``) as configured for Oriented
R-CNN: one anchor size per level (``stride * scale``) and three aspect ratios.
"""

from collections.abc import Sequence

import torch

__all__ = ["AnchorGenerator"]


class AnchorGenerator:
    """Generate the anchors of every feature level.

    Args:
        strides: Stride of each feature level, in input pixels.
        ratios: Anchor aspect ratios ``h / w``.
        scales: Anchor sizes relative to the stride (side ``stride * scale`` for ratio 1).
    """

    def __init__(
        self,
        strides: Sequence[int] = (4, 8, 16, 32, 64),
        ratios: Sequence[float] = (0.5, 1.0, 2.0),
        scales: Sequence[float] = (8.0,),
    ) -> None:
        """Store the configuration and precompute the base anchors of each level.

        Args:
            strides: Stride of each feature level, in input pixels.
            ratios: Anchor aspect ratios ``h / w``.
            scales: Anchor sizes relative to the stride.
        """
        self.strides = tuple(strides)
        self.ratios = tuple(ratios)
        self.scales = tuple(scales)
        self.base_anchors = [self._base_anchors(s) for s in self.strides]

    @property
    def num_anchors(self) -> int:
        """Number of anchors per feature location.

        Returns:
            ``len(ratios) * len(scales)``.
        """
        return len(self.ratios) * len(self.scales)

    def _base_anchors(self, stride: int) -> torch.Tensor:
        """Anchors centred on the origin for one level.

        Args:
            stride: Level stride, used as the base size.

        Returns:
            ``(A, 4)`` float32 boxes ``(x1, y1, x2, y2)``, ratio-major then scale.
        """
        ratios = torch.tensor(self.ratios, dtype=torch.float32)
        scales = torch.tensor(self.scales, dtype=torch.float32)
        h_ratios = torch.sqrt(ratios)
        w_ratios = 1 / h_ratios
        ws = (stride * w_ratios[:, None] * scales[None, :]).reshape(-1)
        hs = (stride * h_ratios[:, None] * scales[None, :]).reshape(-1)
        return torch.stack([-0.5 * ws, -0.5 * hs, 0.5 * ws, 0.5 * hs], dim=-1)

    def grid_anchors(
        self, sizes: Sequence[tuple[int, int]], device: torch.device | str = "cpu"
    ) -> list[torch.Tensor]:
        """Anchors of every location of every level.

        Args:
            sizes: ``(H, W)`` of each feature level, finest first.
            device: Device of the anchors.

        Returns:
            One ``(H * W * A, 4)`` float32 tensor of ``(x1, y1, x2, y2)`` boxes per level,
            ordered by row, then column, then anchor (the order of a ``(A, H, W)`` head output
            permuted to ``(H, W, A)`` and flattened).

        Raises:
            ValueError: If the number of sizes differs from the number of strides.
        """
        if len(sizes) != len(self.strides):
            raise ValueError(f"expected {len(self.strides)} feature sizes, got {len(sizes)}")
        anchors = []
        for (height, width), stride, base in zip(
            sizes, self.strides, self.base_anchors, strict=True
        ):
            shift_x = torch.arange(width, device=device, dtype=torch.float32) * stride
            shift_y = torch.arange(height, device=device, dtype=torch.float32) * stride
            yy, xx = torch.meshgrid(shift_y, shift_x, indexing="ij")
            shifts = torch.stack([xx, yy, xx, yy], dim=-1).reshape(-1, 1, 4)
            anchors.append((shifts + base.to(device)[None]).reshape(-1, 4))
        return anchors
