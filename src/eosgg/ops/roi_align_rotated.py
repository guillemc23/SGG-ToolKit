"""Rotated RoI align in pure PyTorch.

Replaces ``mmcv.ops.RoIAlignRotated``. Sampling follows the mmcv / detectron2 CUDA kernels
exactly: each output bin averages ``sampling_ratio x sampling_ratio`` bilinear samples taken at
regular positions inside the rotated bin; samples further than one pixel outside the feature
map contribute zero, and samples within that margin are clamped to the border.

Only a fixed, positive ``sampling_ratio`` is supported (the adaptive ``0`` mode of mmcv would
need a different grid per RoI). The STAR detector configs use ``sample_num=2``.
"""

import torch
from torch import nn

__all__ = ["RoIAlignRotated", "roi_align_rotated"]


def roi_align_rotated(
    features: torch.Tensor,
    rois: torch.Tensor,
    output_size: int | tuple[int, int],
    spatial_scale: float,
    sampling_ratio: int = 2,
    aligned: bool = True,
    clockwise: bool = True,
) -> torch.Tensor:
    """Pool features inside rotated regions of interest.

    Args:
        features: Feature maps of shape ``(N, C, H, W)``.
        rois: Regions of shape ``(K, 6)`` as ``(batch_index, cx, cy, w, h, angle)`` in input
            image coordinates, angle in radians.
        output_size: Output height and width ``(PH, PW)``, or a single int for a square grid.
        spatial_scale: Factor that maps image coordinates to feature coordinates, for example
            ``1 / 16`` for a stride-16 feature map.
        sampling_ratio: Number of bilinear samples per bin along each axis. Must be positive.
        aligned: If true, shift coordinates by half a pixel so that pixel centres are at
            ``i + 0.5`` (mmcv's ``aligned=True``). If false, RoI sides are clamped to at least
            one feature pixel.
        clockwise: If true (default), the angle uses the eosgg / mmrotate le90 sense, where a
            box corner is ``centre + R(angle) @ (+-w/2, +-h/2)`` in image coordinates. This
            matches mmcv's ``clockwise=True``. If false, the angle sense is reversed, as in
            mmcv's default ``clockwise=False``.

    Returns:
        Pooled features of shape ``(K, C, PH, PW)``, same dtype and device as ``features``.

    Raises:
        ValueError: If the shapes are invalid or ``sampling_ratio`` is not positive.
    """
    if features.ndim != 4:
        raise ValueError(f"features must have shape (N, C, H, W), got {tuple(features.shape)}")
    if rois.ndim != 2 or rois.shape[1] != 6:
        raise ValueError(f"rois must have shape (K, 6), got {tuple(rois.shape)}")
    if sampling_ratio <= 0:
        raise ValueError(f"sampling_ratio must be positive, got {sampling_ratio}")
    pooled_h, pooled_w = (output_size, output_size) if isinstance(output_size, int) else output_size

    num_images, channels, height, width = features.shape
    num_rois = rois.shape[0]
    if num_rois == 0:
        return features.new_zeros((0, channels, pooled_h, pooled_w))

    rois = rois.to(features.dtype)
    batch_idx = rois[:, 0].long()
    offset = 0.5 if aligned else 0.0
    cx = rois[:, 1] * spatial_scale - offset
    cy = rois[:, 2] * spatial_scale - offset
    roi_w = rois[:, 3] * spatial_scale
    roi_h = rois[:, 4] * spatial_scale
    if not aligned:
        roi_w = roi_w.clamp(min=1.0)
        roi_h = roi_h.clamp(min=1.0)
    theta = -rois[:, 5] if clockwise else rois[:, 5]

    # Sample positions in the RoI frame, in units of bins: bin index + (i + 0.5) / ratio.
    steps_h = torch.arange(pooled_h * sampling_ratio, device=features.device, dtype=rois.dtype)
    steps_w = torch.arange(pooled_w * sampling_ratio, device=features.device, dtype=rois.dtype)
    yy = (
        -roi_h[:, None] / 2
        + (steps_h[None, :] + 0.5) / sampling_ratio * (roi_h / pooled_h)[:, None]
    )
    xx = (
        -roi_w[:, None] / 2
        + (steps_w[None, :] + 0.5) / sampling_ratio * (roi_w / pooled_w)[:, None]
    )
    cos = torch.cos(theta)[:, None, None]
    sin = torch.sin(theta)[:, None, None]
    ys = yy[:, :, None] * cos - xx[:, None, :] * sin + cy[:, None, None]  # (K, SH, SW)
    xs = yy[:, :, None] * sin + xx[:, None, :] * cos + cx[:, None, None]

    flat = features.permute(0, 2, 3, 1).reshape(num_images * height * width, channels)
    samples = _bilinear_sample(flat, batch_idx, ys.flatten(1), xs.flatten(1), height, width)
    samples = samples.view(
        num_rois, pooled_h, sampling_ratio, pooled_w, sampling_ratio, channels
    ).mean(dim=(2, 4))
    return samples.permute(0, 3, 1, 2).contiguous()


def _bilinear_sample(
    flat_features: torch.Tensor,
    batch_idx: torch.Tensor,
    ys: torch.Tensor,
    xs: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Bilinearly sample feature vectors with mmcv / detectron2 border handling.

    Args:
        flat_features: Features flattened to shape ``(N * H * W, C)`` in ``(n, y, x)`` order.
        batch_idx: Image index of each RoI, ``int64`` of shape ``(K,)``.
        ys: Sample rows in feature pixels, shape ``(K, S)``.
        xs: Sample columns in feature pixels, shape ``(K, S)``.
        height: Feature map height ``H``.
        width: Feature map width ``W``.

    Returns:
        Sampled features of shape ``(K, S, C)``. Samples outside ``[-1, H] x [-1, W]`` are
        zero.
    """
    inside = (ys >= -1.0) & (ys <= height) & (xs >= -1.0) & (xs <= width)
    ys = ys.clamp(min=0.0)
    xs = xs.clamp(min=0.0)
    y_low, y_high, ys = _neighbours(ys, height)
    x_low, x_high, xs = _neighbours(xs, width)
    ly = ys - y_low.to(ys.dtype)
    lx = xs - x_low.to(xs.dtype)
    hy = 1.0 - ly
    hx = 1.0 - lx

    base = (batch_idx * height * width)[:, None]
    mask = inside.to(flat_features.dtype)
    result = flat_features.new_zeros((*ys.shape, flat_features.shape[1]))
    for row, col, weight in (
        (y_low, x_low, hy * hx),
        (y_low, x_high, hy * lx),
        (y_high, x_low, ly * hx),
        (y_high, x_high, ly * lx),
    ):
        index = base + row * width + col
        result = result + flat_features[index] * (weight * mask)[..., None]
    return result


def _neighbours(coords: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integer neighbours of non-negative sample coordinates along one axis.

    Coordinates at or beyond the last pixel are snapped onto it, as in the mmcv kernel.

    Args:
        coords: Non-negative coordinates, any shape.
        size: Number of pixels along the axis.

    Returns:
        A tuple ``(low, high, coords)``: ``int64`` lower and upper neighbour indices and the
        (possibly snapped) coordinates, all with the shape of ``coords``.
    """
    low = torch.floor(coords).long()
    at_edge = low >= size - 1
    low = torch.where(at_edge, torch.full_like(low, size - 1), low)
    high = torch.where(at_edge, low, low + 1)
    coords = torch.where(at_edge, low.to(coords.dtype), coords)
    return low, high, coords


class RoIAlignRotated(nn.Module):
    """Module wrapper around :func:`roi_align_rotated`.

    Args:
        output_size: Output height and width, or a single int for a square grid.
        spatial_scale: Factor that maps image coordinates to feature coordinates.
        sampling_ratio: Bilinear samples per bin along each axis. Must be positive.
        aligned: Half-pixel alignment, see :func:`roi_align_rotated`.
        clockwise: Angle sense, see :func:`roi_align_rotated`.
    """

    def __init__(
        self,
        output_size: int | tuple[int, int],
        spatial_scale: float,
        sampling_ratio: int = 2,
        aligned: bool = True,
        clockwise: bool = True,
    ) -> None:
        """Store the pooling configuration.

        Args:
            output_size: Output height and width, or a single int for a square grid.
            spatial_scale: Factor that maps image coordinates to feature coordinates.
            sampling_ratio: Bilinear samples per bin along each axis. Must be positive.
            aligned: Half-pixel alignment, see :func:`roi_align_rotated`.
            clockwise: Angle sense, see :func:`roi_align_rotated`.

        Raises:
            ValueError: If ``sampling_ratio`` is not positive.
        """
        super().__init__()
        if sampling_ratio <= 0:
            raise ValueError(f"sampling_ratio must be positive, got {sampling_ratio}")
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio
        self.aligned = aligned
        self.clockwise = clockwise

    def forward(self, features: torch.Tensor, rois: torch.Tensor) -> torch.Tensor:
        """Pool features inside rotated RoIs.

        Args:
            features: Feature maps of shape ``(N, C, H, W)``.
            rois: Regions of shape ``(K, 6)`` as ``(batch_index, cx, cy, w, h, angle)``.

        Returns:
            Pooled features of shape ``(K, C, PH, PW)``.
        """
        return roi_align_rotated(
            features,
            rois,
            self.output_size,
            self.spatial_scale,
            self.sampling_ratio,
            self.aligned,
            self.clockwise,
        )

    def extra_repr(self) -> str:
        """Describe the configuration in the module's ``repr``.

        Returns:
            A comma-separated summary of the constructor arguments.
        """
        return (
            f"output_size={self.output_size}, spatial_scale={self.spatial_scale}, "
            f"sampling_ratio={self.sampling_ratio}, aligned={self.aligned}, "
            f"clockwise={self.clockwise}"
        )
