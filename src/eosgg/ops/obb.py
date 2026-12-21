"""Conversions for oriented bounding boxes (OBB) in the le90 convention.

An oriented box is a row ``(cx, cy, w, h, angle)``:

* ``cx, cy``: centre in pixels (continuous image coordinates, y pointing down).
* ``w, h``: side lengths in pixels. In the le90 convention ``w >= h`` and ``w`` lies along the
  direction given by ``angle``.
* ``angle``: rotation in radians, in ``[-pi/2, pi/2)``. A corner is obtained as
  ``centre + R(angle) @ (+-w/2, +-h/2)`` with ``R`` the standard 2D rotation matrix, which in
  image coordinates is a clockwise rotation on screen. This matches mmrotate's ``le90`` and
  mmcv's ``clockwise=True`` operators.

Polygons are rows ``(x1, y1, x2, y2, x3, y3, x4, y4)`` listing the four corners in order.
"""

import math

import torch

__all__ = [
    "hbb2obb",
    "norm_angle_le90",
    "obb2corners",
    "obb2hbb",
    "obb2poly",
    "poly2obb",
    "poly2obb_min_area",
    "regularize_obb",
]


def norm_angle_le90(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles into the le90 range ``[-pi/2, pi/2)``.

    Args:
        angle: Angles in radians, any shape.

    Returns:
        Angles of the same shape and dtype, wrapped modulo ``pi`` into ``[-pi/2, pi/2)``.
    """
    return torch.remainder(angle + math.pi / 2, math.pi) - math.pi / 2


def regularize_obb(boxes: torch.Tensor) -> torch.Tensor:
    """Bring arbitrary ``(cx, cy, w, h, angle)`` boxes into the le90 convention.

    Boxes with ``w < h`` have their sides swapped and their angle rotated by ``pi/2``, so the
    returned boxes satisfy ``w >= h``. Angles are then wrapped into ``[-pi/2, pi/2)``. The
    geometric rectangle described by each box is unchanged.

    Args:
        boxes: Oriented boxes of shape ``(..., 5)`` as ``(cx, cy, w, h, angle)``, angle in
            radians, in any angle convention.

    Returns:
        Oriented boxes of shape ``(..., 5)`` in the le90 convention.

    Raises:
        ValueError: If the last dimension is not of size 5.
    """
    _check_last_dim(boxes, 5, "boxes")
    cx, cy, w, h, angle = boxes.unbind(-1)
    swap = w < h
    new_w = torch.where(swap, h, w)
    new_h = torch.where(swap, w, h)
    new_angle = norm_angle_le90(torch.where(swap, angle + math.pi / 2, angle))
    return torch.stack((cx, cy, new_w, new_h, new_angle), dim=-1)


def obb2corners(boxes: torch.Tensor) -> torch.Tensor:
    """Compute the four corners of oriented boxes.

    Corners are ordered as in mmrotate's ``obb2poly_le90``: ``(-w/2, -h/2)``, ``(+w/2, -h/2)``,
    ``(+w/2, +h/2)``, ``(-w/2, +h/2)`` in the box frame, then rotated and translated.

    Args:
        boxes: Oriented boxes of shape ``(..., 5)`` as ``(cx, cy, w, h, angle)``, angle in
            radians.

    Returns:
        Corners of shape ``(..., 4, 2)`` as ``(x, y)`` pixel coordinates.

    Raises:
        ValueError: If the last dimension is not of size 5.
    """
    _check_last_dim(boxes, 5, "boxes")
    cx, cy, w, h, angle = boxes.unbind(-1)
    cos, sin = torch.cos(angle), torch.sin(angle)
    # Half-extent vectors along the box's width and height axes.
    wx, wy = cos * w / 2, sin * w / 2
    hx, hy = -sin * h / 2, cos * h / 2
    xs = torch.stack((cx - wx - hx, cx + wx - hx, cx + wx + hx, cx - wx + hx), dim=-1)
    ys = torch.stack((cy - wy - hy, cy + wy - hy, cy + wy + hy, cy - wy + hy), dim=-1)
    return torch.stack((xs, ys), dim=-1)


def obb2poly(boxes: torch.Tensor) -> torch.Tensor:
    """Convert oriented boxes to flat 8-value polygons.

    Args:
        boxes: Oriented boxes of shape ``(..., 5)`` as ``(cx, cy, w, h, angle)``, angle in
            radians.

    Returns:
        Polygons of shape ``(..., 8)`` as ``(x1, y1, ..., x4, y4)``, corner order as in
        :func:`obb2corners`.
    """
    corners = obb2corners(boxes)
    return corners.flatten(start_dim=-2)


def poly2obb(polys: torch.Tensor) -> torch.Tensor:
    """Convert 4-point polygons to le90 oriented boxes.

    This is a port of mmrotate's ``poly2obb_le90``. The centre is the midpoint of the diagonal
    ``p1 p3``. The sides are ``|p1 p2|`` and ``|p2 p3|``, and the angle is that of the longer
    of the edges ``p1 -> p2`` and ``p1 -> p4``. The conversion is exact for rectangles; for
    other quadrilaterals (for example skewed annotations) it is the same approximation that
    mmrotate makes.

    Args:
        polys: Polygons of shape ``(..., 8)`` as ``(x1, y1, ..., x4, y4)``, corners in order
            (clockwise or counter-clockwise).

    Returns:
        Oriented boxes of shape ``(..., 5)`` as ``(cx, cy, w, h, angle)`` in the le90
        convention.

    Raises:
        ValueError: If the last dimension is not of size 8.
    """
    _check_last_dim(polys, 8, "polys")
    pts = polys.unflatten(-1, (4, 2))
    p1, p2, p3, p4 = pts.unbind(-2)
    edge1 = torch.linalg.vector_norm(p1 - p2, dim=-1)
    edge2 = torch.linalg.vector_norm(p2 - p3, dim=-1)
    angle1 = torch.atan2(p2[..., 1] - p1[..., 1], p2[..., 0] - p1[..., 0])
    angle2 = torch.atan2(p4[..., 1] - p1[..., 1], p4[..., 0] - p1[..., 0])
    angle = norm_angle_le90(torch.where(edge1 > edge2, angle1, angle2))
    centre = (p1 + p3) / 2
    width = torch.maximum(edge1, edge2)
    height = torch.minimum(edge1, edge2)
    return torch.stack((centre[..., 0], centre[..., 1], width, height, angle), dim=-1)


def poly2obb_min_area(polys: torch.Tensor) -> torch.Tensor:
    """Fit the minimum-area rectangle around point sets, as le90 oriented boxes.

    This is a pure-torch replacement for cv2 ``minAreaRect`` as used by mmrotate's
    ``poly2obb_np_le90`` (4 points) and by the legacy relation head's union boxes (8 points).
    The minimum-area rectangle of a convex polygon has a side along one of its hull edges, and
    every hull edge joins two of the points, so all point-pair directions are tried and the
    smallest enclosing rectangle is kept (directions that are not hull edges only give larger
    rectangles). Unlike :func:`poly2obb` it does not depend on point order and stays tight for
    skewed or concave quadrilaterals. When two directions give the same area (for example a
    square), the first one wins, which may differ from cv2's choice in orientation but not in
    area.

    Args:
        polys: Point sets of shape ``(..., 2 * K)`` as ``(x1, y1, ..., xK, yK)`` with
            ``K >= 2``, in any order (4-point polygons are ``(..., 8)``).

    Returns:
        Oriented boxes of shape ``(..., 5)`` as ``(cx, cy, w, h, angle)`` in the le90
        convention.

    Raises:
        ValueError: If the last dimension is odd or smaller than 4.
    """
    if polys.shape[-1] % 2 or polys.shape[-1] < 4:
        raise ValueError(
            f"polys must have an even last dimension of at least 4, got {tuple(polys.shape)}"
        )
    num_points = polys.shape[-1] // 2
    pts = polys.unflatten(-1, (num_points, 2))  # (..., K, 2)
    first, second = torch.triu_indices(num_points, num_points, 1, device=polys.device)
    edges = pts[..., second, :] - pts[..., first, :]  # (..., D, 2), D = K(K-1)/2 directions
    angles = torch.atan2(edges[..., 1], edges[..., 0])  # (..., D)
    cos, sin = torch.cos(angles)[..., None], torch.sin(angles)[..., None]  # (..., D, 1)
    x, y = pts[..., None, :, 0], pts[..., None, :, 1]  # (..., 1, K)
    u = x * cos + y * sin  # coordinates along each direction, (..., D, K)
    v = y * cos - x * sin
    u_min, u_max = u.amin(dim=-1), u.amax(dim=-1)
    v_min, v_max = v.amin(dim=-1), v.amax(dim=-1)
    best = ((u_max - u_min) * (v_max - v_min)).argmin(dim=-1, keepdim=True)  # (..., 1)

    def pick(values: torch.Tensor) -> torch.Tensor:
        """Select the value of the best direction.

        Args:
            values: Per-direction values of shape ``(..., D)``.

        Returns:
            Values of shape ``(...)``.
        """
        return values.gather(-1, best).squeeze(-1)

    angle = pick(angles)
    width = pick(u_max - u_min)
    height = pick(v_max - v_min)
    u_c = pick(u_max + u_min) / 2
    v_c = pick(v_max + v_min) / 2
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    cx = u_c * cos_a - v_c * sin_a
    cy = u_c * sin_a + v_c * cos_a
    return regularize_obb(torch.stack((cx, cy, width, height, angle), dim=-1))


def obb2hbb(boxes: torch.Tensor) -> torch.Tensor:
    """Compute the axis-aligned box enclosing each oriented box.

    Args:
        boxes: Oriented boxes of shape ``(..., 5)`` as ``(cx, cy, w, h, angle)``, angle in
            radians.

    Returns:
        Horizontal boxes of shape ``(..., 4)`` as ``(x1, y1, x2, y2)``.

    Raises:
        ValueError: If the last dimension is not of size 5.
    """
    _check_last_dim(boxes, 5, "boxes")
    cx, cy, w, h, angle = boxes.unbind(-1)
    cos, sin = torch.cos(angle).abs(), torch.sin(angle).abs()
    half_x = (w * cos + h * sin) / 2
    half_y = (w * sin + h * cos) / 2
    return torch.stack((cx - half_x, cy - half_y, cx + half_x, cy + half_y), dim=-1)


def hbb2obb(boxes: torch.Tensor) -> torch.Tensor:
    """Convert axis-aligned boxes to le90 oriented boxes.

    Wide boxes get angle 0. Tall boxes (height greater than width) get angle ``-pi/2`` with
    their sides swapped, so the result satisfies the le90 ``w >= h`` rule.

    Args:
        boxes: Horizontal boxes of shape ``(..., 4)`` as ``(x1, y1, x2, y2)``.

    Returns:
        Oriented boxes of shape ``(..., 5)`` as ``(cx, cy, w, h, angle)`` in the le90
        convention.

    Raises:
        ValueError: If the last dimension is not of size 4.
    """
    _check_last_dim(boxes, 4, "boxes")
    x1, y1, x2, y2 = boxes.unbind(-1)
    obb = torch.stack(
        ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, torch.zeros_like(x1)), dim=-1
    )
    return regularize_obb(obb)


def _check_last_dim(tensor: torch.Tensor, size: int, name: str) -> None:
    """Validate the size of a tensor's last dimension.

    Args:
        tensor: Tensor to check.
        size: Required size of the last dimension.
        name: Argument name used in the error message.

    Raises:
        ValueError: If ``tensor`` is 0-dimensional or its last dimension is not ``size``.
    """
    if tensor.ndim == 0 or tensor.shape[-1] != size:
        raise ValueError(f"{name} must have shape (..., {size}), got {tuple(tensor.shape)}")
