"""Polygon rasterisation that reproduces OpenCV's ``cv2.fillPoly`` bit for bit, in pure torch.

The legacy relation head draws each box of a pair into a small binary "layout mask" with
``cv2.fillPoly(canvas, [points], 1)`` (8-connected, no sub-pixel shift). The masks feed a
convolution, so matching them exactly keeps the relation features identical. OpenCV fills a
polygon in two passes, both reproduced here:

1. **Outline**: every edge is drawn as an 8-connected Bresenham line (``cv2.LineIterator``,
   left to right), after Cohen-Sutherland clipping to the canvas (``cv2.clipLine``) when an
   end point lies outside it.
2. **Scanlines**: edges become 16.16 fixed-point line equations (``CollectPolyEdges``) and
   every row is filled between consecutive pairs of edge crossings (``FillEdgeCollection``).
   An edge with an end point outside the canvas takes its x from the clipped segment but keeps
   its original rows, a quirk of OpenCV 4 that matters near the borders.

The emulation was checked against ``cv2.fillPoly`` of OpenCV 4.11 on 80,000 random rotated
rectangles, inside and across the canvas border (see the vault note on ``eosgg.ops.raster``).
"""

import torch

__all__ = ["fill_poly"]

_SHIFT = 16
_ONE = 1 << _SHIFT
_FAR = 1 << 62  # x of an inactive edge: sorts after every real crossing


def fill_poly(points: torch.Tensor, size: int) -> torch.Tensor:
    """Rasterise closed polygons on a square canvas exactly like ``cv2.fillPoly``.

    Args:
        points: ``(N, K, 2)`` integer vertices ``(x, y)`` in pixels, ``K >= 2``, one closed
            polygon per row (the last vertex joins the first). Vertices may lie outside the
            canvas.
        size: Side of the square canvas in pixels.

    Returns:
        ``(N, size, size)`` boolean masks indexed ``[polygon, y, x]``.

    Raises:
        ValueError: If ``points`` is not of shape ``(N, K, 2)`` with ``K >= 2``.
    """
    if points.dim() != 3 or points.shape[-1] != 2 or points.shape[1] < 2:
        raise ValueError(f"points must have shape (N, K >= 2, 2), got {tuple(points.shape)}")
    points = points.long()
    num, corners = points.shape[:2]
    mask = torch.zeros(num, size * size, dtype=torch.bool, device=points.device)
    if num == 0:
        return mask.view(0, size, size)
    start = points.roll(1, dims=1).reshape(-1, 2)  # edge i joins vertex i - 1 to vertex i
    end = points.reshape(-1, 2)
    x0, y0, x1, y1 = start[:, 0], start[:, 1], end[:, 0], end[:, 1]
    inside = ((start >= 0) & (start < size) & (end >= 0) & (end < size)).all(dim=1)
    cx0, cy0, cx1, cy1, clipped_ok = _clip_line(x0, y0, x1, y1, size)
    polygon = torch.arange(num, device=points.device).repeat_interleave(corners)

    # Outline: Bresenham lines over the clipped segments.
    draw = inside | clipped_ok
    lx0 = torch.where(inside, x0, cx0)
    ly0 = torch.where(inside, y0, cy0)
    lx1 = torch.where(inside, x1, cx1)
    ly1 = torch.where(inside, y1, cy1)
    _draw_lines(mask, polygon[draw], lx0[draw], ly0[draw], lx1[draw], ly1[draw], size)

    # Scanlines.
    rows = _scanline_spans(x0, y0, x1, y1, cx0, cy0, cx1, cy1, inside, size)
    mask |= _fill_rows(rows.view(num, corners, size), size).view(num, size * size)
    return mask.view(num, size, size)


def _clip_line(
    x1: torch.Tensor, y1: torch.Tensor, x2: torch.Tensor, y2: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clip segments to the canvas like ``cv2.clipLine`` (Cohen-Sutherland, C truncation).

    As in OpenCV, the end points are updated step by step even when the segment turns out to
    miss the canvas; :func:`_scanline_spans` relies on these partially clipped values.

    Args:
        x1: ``(M,)`` int64 x of the first end points.
        y1: ``(M,)`` int64 y of the first end points.
        x2: ``(M,)`` int64 x of the second end points.
        y2: ``(M,)`` int64 y of the second end points.
        size: Canvas side.

    Returns:
        ``(x1, y1, x2, y2, ok)``: the clipped ``(M,)`` int64 end points and a ``(M,)`` boolean
        that is true when the clipped segment lies on the canvas.
    """
    last = size - 1

    def code(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Cohen-Sutherland outcode: 1 left, 2 right, 4 above, 8 below.

        Args:
            x: ``(M,)`` int64 x.
            y: ``(M,)`` int64 y.

        Returns:
            ``(M,)`` int64 codes.
        """
        return (x < 0).long() + (x > last).long() * 2 + (y < 0).long() * 4 + (y > last).long() * 8

    def shift(num: torch.Tensor, step: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        """Compute ``(int64)((double)num * step / den)`` as OpenCV does.

        Args:
            num: ``(M,)`` int64 distance to the clipping line.
            step: ``(M,)`` int64 extent of the segment along the other axis.
            den: ``(M,)`` int64 extent of the segment along this axis.

        Returns:
            ``(M,)`` int64 offsets, truncated toward zero (0 where ``den`` is 0).
        """
        safe = torch.where(den == 0, torch.ones_like(den), den)
        return (num.double() * step.double() / safe.double()).trunc().long()

    c1, c2 = code(x1, y1), code(x2, y2)
    active = ((c1 & c2) == 0) & ((c1 | c2) != 0)

    # Clip in y first, the first end point and then the second.
    m = active & ((c1 & 12) != 0)
    a = torch.where(c1 < 8, 0, last)
    x1 = torch.where(m, x1 + shift(a - y1, x2 - x1, y2 - y1), x1)
    y1 = torch.where(m, a, y1)
    c1 = torch.where(m, (x1 < 0).long() + (x1 > last).long() * 2, c1)
    m = active & ((c2 & 12) != 0)
    a = torch.where(c2 < 8, 0, last)
    x2 = torch.where(m, x2 + shift(a - y2, x2 - x1, y2 - y1), x2)
    y2 = torch.where(m, a, y2)
    c2 = torch.where(m, (x2 < 0).long() + (x2 > last).long() * 2, c2)

    # Then in x.
    active = active & ((c1 & c2) == 0) & ((c1 | c2) != 0)
    m = active & (c1 != 0)
    a = torch.where(c1 == 1, 0, last)
    y1 = torch.where(m, y1 + shift(a - x1, y2 - y1, x2 - x1), y1)
    x1 = torch.where(m, a, x1)
    c1 = torch.where(m, 0, c1)
    m = active & (c2 != 0)
    a = torch.where(c2 == 1, 0, last)
    y2 = torch.where(m, y2 + shift(a - x2, y2 - y1, x2 - x1), y2)
    x2 = torch.where(m, a, x2)
    c2 = torch.where(m, 0, c2)
    return x1, y1, x2, y2, (c1 | c2) == 0


def _draw_lines(
    mask: torch.Tensor,
    polygon: torch.Tensor,
    x0: torch.Tensor,
    y0: torch.Tensor,
    x1: torch.Tensor,
    y1: torch.Tensor,
    size: int,
) -> None:
    """Draw 8-connected Bresenham lines like ``cv2.LineIterator`` (left to right).

    Args:
        mask: ``(N, size * size)`` boolean canvases, modified in place.
        polygon: ``(M,)`` int64 canvas index of each segment.
        x0: ``(M,)`` int64 x of the first end points, on the canvas.
        y0: ``(M,)`` int64 y of the first end points, on the canvas.
        x1: ``(M,)`` int64 x of the second end points, on the canvas.
        y1: ``(M,)`` int64 y of the second end points, on the canvas.
        size: Canvas side.
    """
    swap = x1 < x0
    x0, y0, x1, y1 = (
        torch.where(swap, x1, x0),
        torch.where(swap, y1, y0),
        torch.where(swap, x0, x1),
        torch.where(swap, y0, y1),
    )
    dx, dy = x1 - x0, y1 - y0
    step_y = torch.where(dy < 0, -1, 1)
    dy = dy.abs()
    y_major = dy > dx
    major = torch.where(y_major, dy, dx)
    minor = torch.where(y_major, dx, dy)
    err = major - 2 * minor
    x, y = x0.clone(), y0.clone()
    for k in range(size):  # a clipped segment has at most `size` pixels
        on = (k <= major) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
        mask[polygon[on], (y * size + x)[on]] = True
        minor_step = (err < 0).long()
        err = err + minor_step * 2 * major - 2 * minor
        x = x + torch.where(y_major, minor_step, 1)
        y = y + step_y * torch.where(y_major, 1, minor_step)


def _scanline_spans(
    x0: torch.Tensor,
    y0: torch.Tensor,
    x1: torch.Tensor,
    y1: torch.Tensor,
    cx0: torch.Tensor,
    cy0: torch.Tensor,
    cx1: torch.Tensor,
    cy1: torch.Tensor,
    inside: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Fixed-point x of every edge on every row, like OpenCV's ``CollectPolyEdges``.

    Args:
        x0: ``(M,)`` int64 x of the edge starts.
        y0: ``(M,)`` int64 y of the edge starts.
        x1: ``(M,)`` int64 x of the edge ends.
        y1: ``(M,)`` int64 y of the edge ends.
        cx0: ``(M,)`` int64 clipped x of the edge starts (see :func:`_clip_line`).
        cy0: ``(M,)`` int64 clipped y of the edge starts.
        cx1: ``(M,)`` int64 clipped x of the edge ends.
        cy1: ``(M,)`` int64 clipped y of the edge ends.
        inside: ``(M,)`` true for edges with both end points on the canvas.
        size: Canvas side.

    Returns:
        ``(M, size)`` int64 16.16 fixed-point crossing of each edge with each row, or
        ``_FAR`` where the edge does not cross the row.
    """
    # Reference points of the line equation: the clipped segment for edges leaving the
    # canvas (x always, y only when the clipped segment is not horizontal).
    use_clip_y = ~inside & (cy0 != cy1)
    rx0 = torch.where(inside, x0, cx0) << _SHIFT
    rx1 = torch.where(inside, x1, cx1) << _SHIFT
    ry0 = torch.where(use_clip_y, cy0, y0)
    ry1 = torch.where(use_clip_y, cy1, y1)
    den = ry1 - ry0
    slope = torch.div(rx1 - rx0, torch.where(den == 0, 1, den), rounding_mode="trunc")
    down = y0 < y1
    top = torch.where(down, y0, y1)
    bottom = torch.where(down, y1, y0)
    x_top = torch.where(down, rx0 + (y0 - ry0) * slope, rx1 + (y1 - ry1) * slope)
    row = torch.arange(size, device=x0.device)
    x = x_top[:, None] + (row[None] - top[:, None]) * slope[:, None]  # (M, size)
    active = (row[None] >= top[:, None]) & (row[None] < bottom[:, None]) & (y0 != y1)[:, None]
    return torch.where(active, x, _FAR)


def _fill_rows(rows: torch.Tensor, size: int) -> torch.Tensor:
    """Fill each row between consecutive pairs of sorted edge crossings.

    Args:
        rows: ``(N, K, size)`` int64 crossings of the ``K`` edges of each polygon, from
            :func:`_scanline_spans`.
        size: Canvas side.

    Returns:
        ``(N, size, size)`` boolean masks ``[polygon, y, x]``.
    """
    crossings = rows.transpose(1, 2).sort(dim=-1).values  # (N, size, K)
    pairs = crossings.shape[-1] // 2
    left = crossings[..., 0 : 2 * pairs : 2]  # (N, size, pairs)
    right = crossings[..., 1 : 2 * pairs : 2]
    valid = right < _FAR
    first = torch.div(left + _ONE - 1, _ONE, rounding_mode="floor")
    last = torch.div(right, _ONE, rounding_mode="floor")
    col = torch.arange(size, device=rows.device)
    spans = (col >= first[..., None]) & (col <= last[..., None]) & valid[..., None]
    return spans.any(dim=2)  # (N, size, size)
