"""Transforms on torchgeo-style scene-graph sample dicts.

Each transform takes and returns a sample dict as produced by :mod:`eosgg.data.star`. Geometric
transforms move the image and the canonical ``bbox_xywha`` boxes together and then rebuild the
derived ``bbox`` (corners) and ``bbox_xyxy`` keys, so all three always agree. Labels and
relations are unchanged: no transform here drops objects.

Flip semantics follow mmrotate's training ``RRandomFlip`` for le90 boxes (checked by the MMCV
parity tests), with continuous coordinates (``W - x`` rather than ``W - x - 1``, ADR-0006).
"""

from collections.abc import Callable, Sequence
from typing import Literal

import torch
from torchgeo.datasets.utils import Sample

from eosgg.ops.obb import norm_angle_le90, obb2hbb, obb2poly, regularize_obb

__all__ = ["Compose", "Normalize", "RandomFlip", "RandomRotate90", "flip", "rotate90"]

FlipDirection = Literal["horizontal", "vertical", "diagonal"]


def _set_boxes(sample: Sample, boxes: torch.Tensor) -> None:
    """Store new oriented boxes and rebuild the derived box keys in place.

    Args:
        sample: Sample dict to update.
        boxes: ``(N, 5)`` le90 OBBs.
    """
    sample["bbox_xywha"] = boxes
    if "bbox" in sample:
        sample["bbox"] = obb2poly(boxes)
    if "bbox_xyxy" in sample:
        sample["bbox_xyxy"] = obb2hbb(boxes)


def flip(sample: Sample, direction: FlipDirection) -> Sample:
    """Mirror a sample's image and boxes.

    Args:
        sample: Sample dict with ``image`` ``(C, H, W)`` and optionally ``bbox_xywha``.
        direction: ``"horizontal"`` (left-right), ``"vertical"`` (top-bottom) or
            ``"diagonal"`` (both, a half turn).

    Returns:
        A new sample dict with the flipped entries.
    """
    out = dict(sample)
    image = sample["image"]
    height, width = image.shape[-2:]
    dims = {"horizontal": [-1], "vertical": [-2], "diagonal": [-2, -1]}[direction]
    out["image"] = image.flip(dims)
    if "bbox_xywha" in sample:
        boxes = sample["bbox_xywha"].clone()
        if direction in ("horizontal", "diagonal"):
            boxes[:, 0] = width - boxes[:, 0]
        if direction in ("vertical", "diagonal"):
            boxes[:, 1] = height - boxes[:, 1]
        if direction != "diagonal":
            boxes[:, 4] = norm_angle_le90(-boxes[:, 4])
        _set_boxes(out, boxes)
    return out


def rotate90(sample: Sample, k: int) -> Sample:
    """Rotate a sample's image and boxes by ``k`` quarter turns counter-clockwise (as displayed).

    One turn maps an image point ``(x, y)`` to ``(y, W - x)`` and swaps the image's width and
    height, like :func:`torch.rot90` on the ``(H, W)`` axes.

    Args:
        sample: Sample dict with ``image`` ``(C, H, W)`` and optionally ``bbox_xywha``.
        k: Number of quarter turns; any integer (negative turns clockwise).

    Returns:
        A new sample dict with the rotated entries.
    """
    out = dict(sample)
    k %= 4
    image = sample["image"]
    out["image"] = torch.rot90(image, k, dims=(-2, -1))
    if "bbox_xywha" in sample:
        boxes = sample["bbox_xywha"].clone()
        width, height = image.shape[-1], image.shape[-2]
        for _ in range(k):
            cx = boxes[:, 0].clone()
            boxes[:, 0] = boxes[:, 1]
            boxes[:, 1] = width - cx
            boxes[:, 4] = boxes[:, 4] - torch.pi / 2
            width, height = height, width
        _set_boxes(out, regularize_obb(boxes))
    return out


class RandomFlip:
    """Randomly mirror samples."""

    def __init__(
        self, p: float = 0.5, directions: Sequence[FlipDirection] = ("horizontal",)
    ) -> None:
        """Create the transform.

        Args:
            p: Probability of flipping a sample.
            directions: Directions to choose from, uniformly, when a flip happens.

        Raises:
            ValueError: If ``p`` is outside ``[0, 1]`` or no direction is given.
        """
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if not directions:
            raise ValueError("at least one direction is required")
        self.p = p
        self.directions = tuple(directions)

    def __call__(self, sample: Sample) -> Sample:
        """Apply the transform.

        Args:
            sample: Sample dict.

        Returns:
            The sample, flipped with probability ``p``.
        """
        if torch.rand(()) >= self.p:
            return sample
        choice = int(torch.randint(len(self.directions), ()))
        return flip(sample, self.directions[choice])


class RandomRotate90:
    """Randomly rotate samples by a multiple of 90 degrees."""

    def __init__(self, p: float = 0.5) -> None:
        """Create the transform.

        Args:
            p: Probability of rotating a sample (by 1, 2 or 3 quarter turns, uniformly).

        Raises:
            ValueError: If ``p`` is outside ``[0, 1]``.
        """
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        """Apply the transform.

        Args:
            sample: Sample dict.

        Returns:
            The sample, rotated with probability ``p``.
        """
        if torch.rand(()) >= self.p:
            return sample
        return rotate90(sample, int(torch.randint(1, 4, ())))


class Normalize:
    """Standardise the image channels: ``(image - mean) / std``."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        """Create the transform.

        Args:
            mean: Per-channel mean, in the image's value range (``[0, 255]`` for STAR).
            std: Per-channel standard deviation.

        Raises:
            ValueError: If the lengths differ or a deviation is not positive.
        """
        if len(mean) != len(std):
            raise ValueError("mean and std must have the same length")
        if any(s <= 0 for s in std):
            raise ValueError("std values must be positive")
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]

    def __call__(self, sample: Sample) -> Sample:
        """Apply the transform.

        Args:
            sample: Sample dict with ``image`` ``(C, H, W)``.

        Returns:
            A new sample dict with the normalised float image.
        """
        out = dict(sample)
        image = sample["image"].float()
        out["image"] = (image - self.mean.to(image.device)) / self.std.to(image.device)
        return out


class Compose:
    """Apply transforms one after the other."""

    def __init__(self, transforms: Sequence[Callable[[Sample], Sample]]) -> None:
        """Create the transform.

        Args:
            transforms: Transforms, applied in order.
        """
        self.transforms = list(transforms)

    def __call__(self, sample: Sample) -> Sample:
        """Apply the transforms.

        Args:
            sample: Sample dict.

        Returns:
            The transformed sample.
        """
        for transform in self.transforms:
            sample = transform(sample)
        return sample
