"""Box coders of the HOD-Net detectors: regression targets to and from boxes.

- :class:`DeltaXYWHBBoxCoder` (horizontal RPN and RoI head of the HBB detector): horizontal
  boxes to horizontal boxes, a port of mmdet's ``DeltaXYWHBBoxCoder``.
- :class:`MidpointOffsetCoder` (oriented RPN): horizontal anchors to oriented proposals, a
  port of mmrotate's ``MidpointOffsetCoder``.
- :class:`DeltaXYWHACoder` (RoI head): oriented proposals to oriented boxes, a port of
  mmrotate's ``DeltaXYWHAOBBoxCoder``.

Oriented boxes are le90 ``(cx, cy, w, h, angle)`` in radians; horizontal boxes are
``(x1, y1, x2, y2)``. Both coders normalise the deltas with ``(delta - mean) / std``.
"""

import math
from collections.abc import Sequence

import torch

from eosgg.ops.obb import norm_angle_le90, obb2hbb, obb2poly, poly2obb

__all__ = ["DeltaXYWHACoder", "DeltaXYWHBBoxCoder", "MidpointOffsetCoder"]

# Largest |log| of a width or height scale applied by a delta: log(1000 / 16).
_MAX_RATIO = abs(math.log(16 / 1000))


class DeltaXYWHBBoxCoder:
    """Encode horizontal boxes as centre and log-size deltas from horizontal reference boxes.

    ``dx = (gx - px) / pw``, ``dy = (gy - py) / ph``, ``dw = log(gw / pw)``,
    ``dh = log(gh / ph)``, with centres and sides of the reference box ``p`` and the target
    ``g`` (continuous coordinates: ``w = x2 - x1``).

    Args:
        means: Means of the four deltas ``(dx, dy, dw, dh)``.
        stds: Standard deviations of the four deltas (HBB RPN: ones; RoI head:
            ``(0.1, 0.1, 0.2, 0.2)``).
    """

    def __init__(
        self,
        means: Sequence[float] = (0.0,) * 4,
        stds: Sequence[float] = (1.0,) * 4,
    ) -> None:
        """Store the normalisation.

        Args:
            means: Means of the four deltas.
            stds: Standard deviations of the four deltas.
        """
        self.means = tuple(means)
        self.stds = tuple(stds)

    def encode(self, rois: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Compute the regression targets of boxes with respect to reference boxes.

        Args:
            rois: ``(N, 4)`` reference boxes ``(x1, y1, x2, y2)``.
            boxes: ``(N, 4)`` target boxes ``(x1, y1, x2, y2)``.

        Returns:
            ``(N, 4)`` normalised deltas ``(dx, dy, dw, dh)``.
        """
        rois, boxes = rois.float(), boxes.float()
        pxy, pwh = (rois[:, :2] + rois[:, 2:]) * 0.5, rois[:, 2:] - rois[:, :2]
        gxy, gwh = (boxes[:, :2] + boxes[:, 2:]) * 0.5, boxes[:, 2:] - boxes[:, :2]
        deltas = torch.cat([(gxy - pxy) / pwh, torch.log(gwh / pwh)], dim=1)
        return (deltas - deltas.new_tensor(self.means)) / deltas.new_tensor(self.stds)

    def decode(
        self,
        rois: torch.Tensor,
        deltas: torch.Tensor,
        max_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Apply deltas to reference boxes, for one or several classes at once.

        Args:
            rois: ``(N, 4)`` reference boxes ``(x1, y1, x2, y2)``.
            deltas: ``(N, 4 K)`` normalised deltas, ``K`` boxes per reference (``K = 1`` for
                the RPN, one per class for a class-specific RoI head).
            max_shape: Image ``(H, W)``; if given, ``x`` is clamped to ``[0, W]`` and ``y`` to
                ``[0, H]``.

        Returns:
            ``(N, 4 K)`` boxes ``(x1, y1, x2, y2)``.
        """
        num, per_roi = deltas.shape[0], deltas.shape[1] // 4
        if num == 0:
            return deltas
        flat = deltas.reshape(-1, 4) * deltas.new_tensor(self.stds) + deltas.new_tensor(self.means)
        ref = rois.repeat(1, per_roi).reshape(-1, 4)
        pxy = (ref[:, :2] + ref[:, 2:]) * 0.5
        pwh = ref[:, 2:] - ref[:, :2]
        gxy = pxy + pwh * flat[:, :2]
        gwh = pwh * flat[:, 2:].clamp(-_MAX_RATIO, _MAX_RATIO).exp()
        boxes = torch.cat([gxy - gwh * 0.5, gxy + gwh * 0.5], dim=-1)
        if max_shape is not None:
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, max_shape[1])
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, max_shape[0])
        return boxes.reshape(num, -1)


class MidpointOffsetCoder:
    """Encode oriented boxes as offsets from horizontal anchors (Oriented R-CNN RPN).

    A box is described by its enclosing horizontal box ``(x, y, w, h)`` plus the offsets
    ``a`` and ``b`` of the box corners on the top and right sides of that horizontal box,
    relative to its centre (``da = (a - x) / w``, ``db = (b - y) / h``).

    Args:
        means: Means of the six deltas ``(dx, dy, dw, dh, da, db)``.
        stds: Standard deviations of the six deltas.
    """

    def __init__(
        self,
        means: Sequence[float] = (0.0,) * 6,
        stds: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 0.5, 0.5),
    ) -> None:
        """Store the normalisation.

        Args:
            means: Means of the six deltas.
            stds: Standard deviations of the six deltas.
        """
        self.means = tuple(means)
        self.stds = tuple(stds)

    def encode(self, anchors: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Compute the regression targets of boxes with respect to anchors.

        Args:
            anchors: ``(N, 4)`` horizontal anchors ``(x1, y1, x2, y2)``.
            boxes: ``(N, 5)`` le90 oriented target boxes.

        Returns:
            ``(N, 6)`` normalised deltas ``(dx, dy, dw, dh, da, db)``.
        """
        anchors, boxes = anchors.float(), boxes.float()
        px = (anchors[:, 0] + anchors[:, 2]) * 0.5
        py = (anchors[:, 1] + anchors[:, 3]) * 0.5
        pw = anchors[:, 2] - anchors[:, 0]
        ph = anchors[:, 3] - anchors[:, 1]
        hbb, poly = obb2hbb(boxes), obb2poly(boxes)
        gx = (hbb[:, 0] + hbb[:, 2]) * 0.5
        gy = (hbb[:, 1] + hbb[:, 3]) * 0.5
        gw = hbb[:, 2] - hbb[:, 0]
        gh = hbb[:, 3] - hbb[:, 1]
        xs, ys = poly[:, 0::2], poly[:, 1::2]
        # x of the top-most corner(s) and y of the right-most corner(s), within 0.1 px.
        top = (ys - ys.min(dim=1, keepdim=True).values).abs() <= 0.1
        right = (xs - xs.max(dim=1, keepdim=True).values).abs() <= 0.1
        ga = torch.where(top, xs, torch.full_like(xs, -1000.0)).max(dim=1).values
        gb = torch.where(right, ys, torch.full_like(ys, -1000.0)).max(dim=1).values
        deltas = torch.stack(
            [
                (gx - px) / pw,
                (gy - py) / ph,
                torch.log(gw / pw),
                torch.log(gh / ph),
                (ga - gx) / gw,
                (gb - gy) / gh,
            ],
            dim=-1,
        )
        return (deltas - deltas.new_tensor(self.means)) / deltas.new_tensor(self.stds)

    def decode(self, anchors: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        """Apply deltas to anchors.

        Width and height scales are clamped to ``[16/1000, 1000/16]`` and the midpoint offsets
        to ``[-0.5, 0.5]``. The decoded quadrilateral is stretched along its diagonals to the
        longest one (making it a rectangle) and converted with :func:`poly2obb` (le90, angle
        of the longest edge).

        Args:
            anchors: ``(N, 4)`` horizontal anchors ``(x1, y1, x2, y2)``.
            deltas: ``(N, 6)`` normalised deltas.

        Returns:
            ``(N, 5)`` le90 oriented boxes.
        """
        deltas = deltas * deltas.new_tensor(self.stds) + deltas.new_tensor(self.means)
        dx, dy, dw, dh, da, db = deltas.unbind(dim=-1)
        dw = dw.clamp(-_MAX_RATIO, _MAX_RATIO)
        dh = dh.clamp(-_MAX_RATIO, _MAX_RATIO)
        px = (anchors[:, 0] + anchors[:, 2]) * 0.5
        py = (anchors[:, 1] + anchors[:, 3]) * 0.5
        pw = anchors[:, 2] - anchors[:, 0]
        ph = anchors[:, 3] - anchors[:, 1]
        gw = pw * dw.exp()
        gh = ph * dh.exp()
        gx = px + pw * dx
        gy = py + ph * dy
        x1, y1 = gx - gw * 0.5, gy - gh * 0.5
        x2, y2 = gx + gw * 0.5, gy + gh * 0.5
        da = da.clamp(-0.5, 0.5)
        db = db.clamp(-0.5, 0.5)
        ga, ga_ = gx + da * gw, gx - da * gw
        gb, gb_ = gy + db * gh, gy - db * gh
        polys = torch.stack([ga, y1, x2, gb, ga_, y2, x1, gb_], dim=-1)
        centre = torch.stack([gx, gy] * 4, dim=-1)
        offsets = polys - centre
        diagonals = torch.sqrt(offsets[:, 0::2] ** 2 + offsets[:, 1::2] ** 2)
        stretch = diagonals.max(dim=-1, keepdim=True).values / diagonals
        rects = offsets * stretch.repeat_interleave(2, dim=-1) + centre
        return poly2obb(rects)


class DeltaXYWHACoder:
    """Encode oriented boxes as deltas from oriented proposals (Oriented R-CNN RoI head).

    Configured as in HOD-Net: centre offsets projected on the proposal axes (``proj_xy``),
    angle deltas without normalisation, and edge swapping so that ``w >= h``.

    Args:
        means: Means of the five deltas ``(dx, dy, dw, dh, da)``.
        stds: Standard deviations of the five deltas.
    """

    def __init__(
        self,
        means: Sequence[float] = (0.0,) * 5,
        stds: Sequence[float] = (0.1, 0.1, 0.2, 0.2, 0.1),
    ) -> None:
        """Store the normalisation.

        Args:
            means: Means of the five deltas.
            stds: Standard deviations of the five deltas.
        """
        self.means = tuple(means)
        self.stds = tuple(stds)

    def encode(self, proposals: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Compute the regression targets of boxes with respect to proposals.

        Of the two equivalent descriptions of a target (``(w, h, a)`` and
        ``(h, w, a + pi/2)``) the one with the smaller angle delta is used.

        Args:
            proposals: ``(N, 5)`` le90 oriented proposals.
            boxes: ``(N, 5)`` le90 oriented target boxes.

        Returns:
            ``(N, 5)`` normalised deltas ``(dx, dy, dw, dh, da)``.
        """
        proposals, boxes = proposals.float(), boxes.float()
        px, py, pw, ph, pa = proposals.unbind(dim=-1)
        gx, gy, gw, gh, ga = boxes.unbind(dim=-1)
        cos, sin = torch.cos(pa), torch.sin(pa)
        dx = (cos * (gx - px) + sin * (gy - py)) / pw
        dy = (-sin * (gx - px) + cos * (gy - py)) / ph
        dtheta1 = norm_angle_le90(ga - pa)
        dtheta2 = norm_angle_le90(ga - pa + math.pi / 2)
        keep = dtheta1.abs() < dtheta2.abs()
        dw = torch.log(torch.where(keep, gw, gh) / pw)
        dh = torch.log(torch.where(keep, gh, gw) / ph)
        da = torch.where(keep, dtheta1, dtheta2)
        deltas = torch.stack([dx, dy, dw, dh, da], dim=-1)
        return (deltas - deltas.new_tensor(self.means)) / deltas.new_tensor(self.stds)

    def decode(
        self,
        proposals: torch.Tensor,
        deltas: torch.Tensor,
        max_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Apply deltas to proposals.

        Args:
            proposals: ``(N, 5)`` le90 oriented proposals.
            deltas: ``(N, 5)`` normalised deltas.
            max_shape: Image ``(H, W)``; if given, box centres are clamped to
                ``[0, W - 1] x [0, H - 1]``.

        Returns:
            ``(N, 5)`` le90 oriented boxes with ``w > h``, or ``w == h`` with the angle turned
            by ``pi / 2`` (mmrotate's edge swap also swaps equal sides).
        """
        deltas = deltas * deltas.new_tensor(self.stds) + deltas.new_tensor(self.means)
        dx, dy, dw, dh, da = deltas.unbind(dim=-1)
        px, py, pw, ph, pa = proposals.unbind(dim=-1)
        dw = dw.clamp(-_MAX_RATIO, _MAX_RATIO)
        dh = dh.clamp(-_MAX_RATIO, _MAX_RATIO)
        gw = pw * dw.exp()
        gh = ph * dh.exp()
        cos, sin = torch.cos(pa), torch.sin(pa)
        gx = dx * pw * cos - dy * ph * sin + px
        gy = dx * pw * sin + dy * ph * cos + py
        ga = norm_angle_le90(pa + da)
        if max_shape is not None:
            gx = gx.clamp(0, max_shape[1] - 1)
            gy = gy.clamp(0, max_shape[0] - 1)
        wide = gw > gh
        w = torch.where(wide, gw, gh)
        h = torch.where(wide, gh, gw)
        angle = norm_angle_le90(torch.where(wide, ga, ga + math.pi / 2))
        return torch.stack([gx, gy, w, h, angle], dim=-1)
