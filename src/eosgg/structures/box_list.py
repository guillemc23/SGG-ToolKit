"""Container for the boxes of one image together with per-box fields.

This is a typed, functional port of ``maskrcnn_benchmark.structures.bounding_box.BoxList`` that
handles both horizontal and oriented boxes. Differences from the legacy class:

* Coordinates are continuous: a box's width is ``x2 - x1`` (no ``+ 1``).
* Every method returns a new :class:`BoxList`; nothing is modified in place.
* Fields are tensors with one row per box; their first dimension is validated. Pairwise data
  such as relation matrices belongs to the scene-graph structures, not to ``BoxList``.
* Oriented boxes are resized exactly by scaling their corners (the legacy code scaled ``w`` and
  ``h`` by ``sqrt(rw * rh)``).

Supported modes:

* ``"xyxy"``: ``(x1, y1, x2, y2)``
* ``"xywh"``: ``(x1, y1, w, h)``
* ``"xywha"``: ``(cx, cy, w, h, angle)``, oriented, le90 convention (see :mod:`eosgg.ops.obb`)
"""

from collections.abc import Sequence
from typing import Literal, Self, get_args

import torch

from eosgg.ops.hbb import batched_nms, box_iou, nms
from eosgg.ops.obb import hbb2obb, norm_angle_le90, obb2hbb, obb2poly, poly2obb
from eosgg.ops.rotated import batched_nms_rotated, box_iou_rotated, nms_rotated

__all__ = [
    "BoxList",
    "BoxMode",
    "FlipMethod",
    "boxlist_iou",
    "boxlist_nms",
    "cat_boxlists",
    "remove_small_boxes",
]

BoxMode = Literal["xyxy", "xywh", "xywha"]
FlipMethod = Literal["horizontal", "vertical"]

_MODE_WIDTH: dict[str, int] = {"xyxy": 4, "xywh": 4, "xywha": 5}


class BoxList:
    """Boxes of a single image with optional per-box fields (labels, scores, ...).

    Args:
        boxes: Box tensor of shape ``(N, 4)`` for ``"xyxy"``/``"xywh"`` or ``(N, 5)`` for
            ``"xywha"``.
        image_size: Image size as ``(width, height)`` in pixels.
        mode: Box format, one of ``"xyxy"``, ``"xywh"`` or ``"xywha"``.

    Attributes:
        boxes: The box tensor.
        size: Image size as ``(width, height)``.
        mode: Box format.
        extra_fields: Mapping from field name to a tensor whose first dimension is ``N``.
    """

    def __init__(
        self, boxes: torch.Tensor, image_size: tuple[int, int], mode: BoxMode = "xyxy"
    ) -> None:
        """Validate and store the boxes.

        Args:
            boxes: Box tensor of shape ``(N, 4)`` or ``(N, 5)`` depending on ``mode``.
            image_size: Image size as ``(width, height)`` in pixels.
            mode: Box format, one of ``"xyxy"``, ``"xywh"`` or ``"xywha"``.

        Raises:
            ValueError: If ``mode`` is unknown or ``boxes`` does not match it.
        """
        if mode not in get_args(BoxMode):
            raise ValueError(f"mode must be one of {get_args(BoxMode)}, got {mode!r}")
        width = _MODE_WIDTH[mode]
        if boxes.ndim != 2 or boxes.shape[1] != width:
            raise ValueError(
                f"boxes in mode {mode!r} must have shape (N, {width}), got {tuple(boxes.shape)}"
            )
        self.boxes: torch.Tensor = boxes
        self.size: tuple[int, int] = (int(image_size[0]), int(image_size[1]))
        self.mode: BoxMode = mode
        self.extra_fields: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ fields

    @property
    def is_oriented(self) -> bool:
        """Whether the boxes are oriented (``"xywha"`` mode).

        Returns:
            ``True`` for oriented boxes, ``False`` for horizontal ones.
        """
        return self.mode == "xywha"

    def add_field(self, name: str, data: torch.Tensor) -> None:
        """Attach a per-box field.

        Args:
            name: Field name, for example ``"labels"`` or ``"scores"``.
            data: Tensor whose first dimension equals the number of boxes.

        Raises:
            ValueError: If ``data`` does not have one row per box.
        """
        if data.ndim == 0 or data.shape[0] != len(self):
            raise ValueError(
                f"field {name!r} must have first dimension {len(self)}, got {tuple(data.shape)}"
            )
        self.extra_fields[name] = data

    def get_field(self, name: str) -> torch.Tensor:
        """Return a field.

        Args:
            name: Field name.

        Returns:
            The field tensor.

        Raises:
            KeyError: If the field does not exist.
        """
        return self.extra_fields[name]

    def has_field(self, name: str) -> bool:
        """Check whether a field exists.

        Args:
            name: Field name.

        Returns:
            ``True`` if the field exists.
        """
        return name in self.extra_fields

    def fields(self) -> list[str]:
        """List the field names.

        Returns:
            Field names in insertion order.
        """
        return list(self.extra_fields)

    def copy_with_fields(self, fields: str | Sequence[str], skip_missing: bool = False) -> Self:
        """Copy the boxes and a subset of the fields.

        Args:
            fields: A field name or a sequence of field names to keep.
            skip_missing: If true, silently ignore names that are not present.

        Returns:
            A new box list sharing the box tensor and the selected field tensors.

        Raises:
            KeyError: If a requested field is missing and ``skip_missing`` is false.
        """
        names = [fields] if isinstance(fields, str) else list(fields)
        out = self._new(self.boxes, self.size, self.mode)
        for name in names:
            if name in self.extra_fields:
                out.extra_fields[name] = self.extra_fields[name]
            elif not skip_missing:
                raise KeyError(f"field {name!r} not found in BoxList with fields {self.fields()}")
        return out

    # ------------------------------------------------------------- conversion

    def convert(self, mode: BoxMode) -> Self:
        """Convert the boxes to another format.

        Converting oriented boxes to a horizontal mode returns their enclosing axis-aligned
        boxes, which loses information.

        Args:
            mode: Target format.

        Returns:
            A new box list in ``mode`` with the same fields.

        Raises:
            ValueError: If ``mode`` is unknown.
        """
        if mode not in get_args(BoxMode):
            raise ValueError(f"mode must be one of {get_args(BoxMode)}, got {mode!r}")
        if mode == self.mode:
            return self._with_boxes(self.boxes)
        xyxy = self._as_xyxy() if not self.is_oriented else obb2hbb(self.boxes)
        if mode == "xyxy":
            return self._with_boxes(xyxy, mode)
        if mode == "xywh":
            return self._with_boxes(
                torch.cat((xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]), dim=1), mode
            )
        return self._with_boxes(hbb2obb(xyxy), mode)

    def _as_xyxy(self) -> torch.Tensor:
        """Return horizontal boxes as ``(x1, y1, x2, y2)``.

        Returns:
            Tensor of shape ``(N, 4)``.

        Raises:
            ValueError: If the boxes are oriented.
        """
        if self.mode == "xyxy":
            return self.boxes
        if self.mode == "xywh":
            return torch.cat((self.boxes[:, :2], self.boxes[:, :2] + self.boxes[:, 2:]), dim=1)
        raise ValueError("oriented boxes have no exact xyxy form; use convert('xyxy')")

    # --------------------------------------------------------- transforms

    def resize(self, size: tuple[int, int]) -> Self:
        """Rescale the boxes to a new image size.

        Horizontal boxes are scaled per axis. Oriented boxes are scaled exactly through their
        corners; with a non-uniform scale the resulting parallelogram is approximated by
        :func:`eosgg.ops.obb.poly2obb`, as mmrotate does.

        Args:
            size: New image size as ``(width, height)``.

        Returns:
            A new box list for the resized image, with the same fields.
        """
        ratio_w = size[0] / self.size[0]
        ratio_h = size[1] / self.size[1]
        if self.is_oriented:
            scale = self.boxes.new_tensor([ratio_w, ratio_h] * 4)
            boxes = poly2obb(obb2poly(self.boxes) * scale)
        else:
            scale = self.boxes.new_tensor([ratio_w, ratio_h, ratio_w, ratio_h])
            boxes = self.boxes * scale
        return self._with_boxes(boxes, size=size)

    def flip(self, method: FlipMethod) -> Self:
        """Mirror the boxes horizontally or vertically within the image.

        Args:
            method: ``"horizontal"`` (left-right) or ``"vertical"`` (top-bottom).

        Returns:
            A new box list with mirrored boxes and the same fields.

        Raises:
            ValueError: If ``method`` is unknown.
        """
        if method not in get_args(FlipMethod):
            raise ValueError(f"method must be one of {get_args(FlipMethod)}, got {method!r}")
        width, height = self.size
        if self.is_oriented:
            cx, cy, w, h, angle = self.boxes.unbind(1)
            if method == "horizontal":
                cx = width - cx
            else:
                cy = height - cy
            # Mirroring either axis reverses the rotation sense.
            boxes = torch.stack((cx, cy, w, h, norm_angle_le90(-angle)), dim=1)
            return self._with_boxes(boxes)
        x1, y1, x2, y2 = self._as_xyxy().unbind(1)
        if method == "horizontal":
            x1, x2 = width - x2, width - x1
        else:
            y1, y2 = height - y2, height - y1
        flipped = self._with_boxes(torch.stack((x1, y1, x2, y2), dim=1), "xyxy")
        return flipped.convert(self.mode)

    def clip_to_image(self, remove_empty: bool = True) -> Self:
        """Clip boxes to the image and optionally drop empty ones.

        Horizontal boxes are clamped to ``[0, width] x [0, height]``. Oriented boxes keep their
        geometry; with ``remove_empty`` the ones whose centre lies outside the image are
        dropped.

        Args:
            remove_empty: If true, remove boxes with non-positive width or height (and, for
                oriented boxes, boxes centred outside the image).

        Returns:
            A new box list with the same fields (rows filtered if ``remove_empty``).
        """
        width, height = self.size
        if self.is_oriented:
            out = self._with_boxes(self.boxes)
            if not remove_empty:
                return out
            cx, cy, w, h, _ = self.boxes.unbind(1)
            keep = (w > 0) & (h > 0) & (cx >= 0) & (cx <= width) & (cy >= 0) & (cy <= height)
            return out[keep]
        xyxy = self._as_xyxy()
        clipped = torch.stack(
            (
                xyxy[:, 0].clamp(0, width),
                xyxy[:, 1].clamp(0, height),
                xyxy[:, 2].clamp(0, width),
                xyxy[:, 3].clamp(0, height),
            ),
            dim=1,
        )
        out = self._with_boxes(clipped, "xyxy").convert(self.mode)
        if not remove_empty:
            return out
        keep = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
        return out[keep]

    # ------------------------------------------------------------- queries

    def area(self) -> torch.Tensor:
        """Compute box areas.

        Returns:
            Areas of shape ``(N,)`` in square pixels.
        """
        if self.mode == "xyxy":
            return (self.boxes[:, 2] - self.boxes[:, 0]) * (self.boxes[:, 3] - self.boxes[:, 1])
        return self.boxes[:, 2] * self.boxes[:, 3]

    def to(self, device: torch.device | str) -> Self:
        """Move the boxes and all fields to a device.

        Args:
            device: Target device.

        Returns:
            A new box list on ``device``.
        """
        out = self._new(self.boxes.to(device), self.size, self.mode)
        out.extra_fields = {k: v.to(device) for k, v in self.extra_fields.items()}
        return out

    def __getitem__(self, index: int | slice | torch.Tensor | Sequence[int]) -> Self:
        """Select boxes (and the matching field rows).

        Args:
            index: Integer, slice, boolean mask or integer index tensor/sequence. An integer
                keeps a single box (the result still has one row).

        Returns:
            A new box list with the selected boxes.
        """
        if isinstance(index, int):
            index = slice(index, index + 1) if index != -1 else slice(-1, None)
        out = self._new(self.boxes[index], self.size, self.mode)
        out.extra_fields = {k: v[index] for k, v in self.extra_fields.items()}
        return out

    def __len__(self) -> int:
        """Return the number of boxes.

        Returns:
            Number of boxes ``N``.
        """
        return int(self.boxes.shape[0])

    def __repr__(self) -> str:
        """Summarise the box list.

        Returns:
            A one-line description with box count, image size, mode and fields.
        """
        return (
            f"{type(self).__name__}(num_boxes={len(self)}, image_width={self.size[0]}, "
            f"image_height={self.size[1]}, mode={self.mode!r}, fields={self.fields()})"
        )

    # ------------------------------------------------------------- helpers

    @classmethod
    def _new(cls, boxes: torch.Tensor, size: tuple[int, int], mode: BoxMode) -> Self:
        """Construct an instance of the same class.

        Args:
            boxes: Box tensor.
            size: Image size as ``(width, height)``.
            mode: Box format.

        Returns:
            A new box list without fields.
        """
        return cls(boxes, size, mode)

    def _with_boxes(
        self,
        boxes: torch.Tensor,
        mode: BoxMode | None = None,
        size: tuple[int, int] | None = None,
    ) -> Self:
        """Build a box list with new boxes and the current fields.

        Args:
            boxes: New box tensor with one row per existing box.
            mode: Format of ``boxes``; defaults to the current mode.
            size: Image size of the result; defaults to the current size.

        Returns:
            A new box list carrying over all fields.
        """
        out = self._new(boxes, size or self.size, mode or self.mode)
        out.extra_fields = dict(self.extra_fields)
        return out


def cat_boxlists(boxlists: Sequence[BoxList]) -> BoxList:
    """Concatenate box lists of the same image.

    Args:
        boxlists: Non-empty sequence of box lists sharing image size, mode and field names.

    Returns:
        A box list with all boxes and concatenated fields.

    Raises:
        ValueError: If the sequence is empty or the box lists are incompatible.
    """
    if not boxlists:
        raise ValueError("cannot concatenate an empty sequence of BoxList")
    first = boxlists[0]
    for other in boxlists[1:]:
        if other.size != first.size or other.mode != first.mode:
            raise ValueError("all BoxList must share image size and mode")
        if set(other.fields()) != set(first.fields()):
            raise ValueError("all BoxList must have the same fields")
    out = BoxList(torch.cat([b.boxes for b in boxlists]), first.size, first.mode)
    for name in first.fields():
        out.extra_fields[name] = torch.cat([b.get_field(name) for b in boxlists])
    return out


def boxlist_iou(boxlist1: BoxList, boxlist2: BoxList) -> torch.Tensor:
    """Pairwise IoU between two box lists of the same image.

    Oriented box lists use :func:`eosgg.ops.rotated.box_iou_rotated`; horizontal ones use
    :func:`eosgg.ops.hbb.box_iou`.

    Args:
        boxlist1: Box list with ``N`` boxes.
        boxlist2: Box list with ``M`` boxes, same image size and orientation kind.

    Returns:
        IoU matrix of shape ``(N, M)``.

    Raises:
        ValueError: If the image sizes differ or one list is oriented and the other is not.
    """
    if boxlist1.size != boxlist2.size:
        raise ValueError(f"image sizes differ: {boxlist1.size} vs {boxlist2.size}")
    if boxlist1.is_oriented != boxlist2.is_oriented:
        raise ValueError("cannot compare oriented and horizontal boxes; convert one first")
    if boxlist1.is_oriented:
        return box_iou_rotated(boxlist1.boxes, boxlist2.boxes)
    return box_iou(boxlist1.convert("xyxy").boxes, boxlist2.convert("xyxy").boxes)


def boxlist_nms(
    boxlist: BoxList,
    nms_thresh: float,
    max_proposals: int = -1,
    score_field: str = "scores",
    label_field: str | None = None,
) -> BoxList:
    """Apply non-maximum suppression to a box list.

    Args:
        boxlist: Box list with a score field.
        nms_thresh: IoU threshold above which lower-scoring boxes are removed.
        max_proposals: Keep at most this many boxes (highest scores first); ``-1`` keeps all.
        score_field: Name of the field holding the scores, shape ``(N,)``.
        label_field: If given, name of an integer field; suppression then only happens between
            boxes with the same label.

    Returns:
        A box list with the kept boxes, sorted by decreasing score.

    Raises:
        KeyError: If the score or label field is missing.
    """
    if nms_thresh <= 0:
        return boxlist
    scores = boxlist.get_field(score_field)
    if boxlist.is_oriented:
        if label_field is None:
            keep = nms_rotated(boxlist.boxes, scores, nms_thresh)
        else:
            keep = batched_nms_rotated(
                boxlist.boxes, scores, boxlist.get_field(label_field), nms_thresh
            )
    else:
        xyxy = boxlist.convert("xyxy").boxes
        if label_field is None:
            keep = nms(xyxy, scores, nms_thresh)
        else:
            keep = batched_nms(xyxy, scores, boxlist.get_field(label_field), nms_thresh)
    if max_proposals > 0:
        keep = keep[:max_proposals]
    return boxlist[keep]


def remove_small_boxes(boxlist: BoxList, min_size: float) -> BoxList:
    """Remove boxes with a side shorter than ``min_size``.

    Args:
        boxlist: Box list to filter.
        min_size: Minimum width and height in pixels.

    Returns:
        A box list with only the boxes whose width and height are both at least ``min_size``.
    """
    if boxlist.is_oriented:
        w, h = boxlist.boxes[:, 2], boxlist.boxes[:, 3]
    else:
        xywh = boxlist.convert("xywh").boxes
        w, h = xywh[:, 2], xywh[:, 3]
    return boxlist[(w >= min_size) & (h >= min_size)]
