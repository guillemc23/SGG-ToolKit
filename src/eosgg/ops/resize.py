"""Bilinear image resizing that reproduces OpenCV's uint8 ``cv2.resize(..., INTER_LINEAR)``.

The legacy test pipeline rescales every STAR image with mmcv's ``imrescale``, i.e.
``cv2.resize`` with ``INTER_LINEAR`` on the uint8 image. OpenCV computes it in fixed point:
11-bit interpolation weights, a horizontal pass kept at full precision, then a vertical pass
whose SIMD kernel (``VResizeLinearVec_32s8u``) drops 4 bits before each 16-bit high multiply.
A float ``torch.nn.functional.interpolate`` differs from it by one grey level on about one
pixel in eight, enough to move the relation features by ~1%. This module repeats the integer
arithmetic. It matches OpenCV 4.11 exactly when shrinking (the STAR case: images are larger
than the 1024-pixel network input) and to within one level on ~0.03% of the pixels when
enlarging.
"""

import torch

__all__ = ["resize_bilinear_u8"]

_COEF_BITS = 11
_COEF_SCALE = 1 << _COEF_BITS


def _axis(src: int, dst: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Source indices and fixed-point weights along one axis (OpenCV ``resizeGeneric``).

    Args:
        src: Source length.
        dst: Destination length.
        device: Device of the results.

    Returns:
        ``(first, second, w_first, w_second)``: ``(dst,)`` int64 source indices of the two
        neighbours and their weights, which sum to ``2 ** 11``.
    """
    pos = ((torch.arange(dst, dtype=torch.float64) + 0.5) * (src / dst) - 0.5).float()
    first = pos.floor()
    frac = pos - first
    first = first.long()
    low, high = first < 0, first >= src - 1
    frac = torch.where(low | high, 0.0, frac)
    first = first.clamp(0, src - 1)
    second = (first + 1).clamp(max=src - 1)
    w_second = torch.round(frac * _COEF_SCALE).long()
    w_first = torch.round((1.0 - frac) * _COEF_SCALE).long()
    return first.to(device), second.to(device), w_first.to(device), w_second.to(device)


def resize_bilinear_u8(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize an 8-bit image exactly like ``cv2.resize(image, (w, h), cv2.INTER_LINEAR)``.

    Args:
        image: ``(C, H, W)`` pixel values in ``[0, 255]`` (any dtype; non-integer values are
            rounded first).
        size: Output ``(height, width)``.

    Returns:
        ``(C, height, width)`` uint8 image.

    Raises:
        ValueError: If ``image`` is not three-dimensional or ``size`` is not positive.
    """
    if image.dim() != 3:
        raise ValueError(f"image must have shape (C, H, W), got {tuple(image.shape)}")
    out_h, out_w = size
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"size must be positive, got {size}")
    pixels = image.round().clamp(0, 255).long() if image.is_floating_point() else image.long()
    height, width = pixels.shape[-2:]
    x0, x1, a0, a1 = _axis(width, out_w, pixels.device)
    y0, y1, b0, b1 = _axis(height, out_h, pixels.device)
    rows = pixels[:, :, x0] * a0 + pixels[:, :, x1] * a1  # (C, H, out_w), scaled by 2 ** 11
    top, bottom = rows[:, y0], rows[:, y1]
    # VResizeLinearVec_32s8u: v_mul_hi(S >> 4, beta) per row, then (sum + 2) >> 2.
    out = (((top >> 4) * b0[:, None]) >> 16) + (((bottom >> 4) * b1[:, None]) >> 16)
    return ((out + 2) >> 2).clamp(0, 255).to(torch.uint8)
