"""HOD-Net inference on large images: an image pyramid over two Oriented R-CNN branches.

A port of ``RotatedTwoStageDetector_Mul.simple_test`` from the STAR toolkit
(``legacy/maskrcnn_benchmark/modeling/detector/two_stage_RS_multi_12.py``):

- **Small images** (longest side at most one tile): the image is tiled at full resolution
  (one padded tile) and run through the *full* branch.
- **Large images**: the image is halved until its longest side fits in one tile. Every
  halving defines a level, downsampled from the original with bilinear interpolation and
  tiled with overlapping windows. The first level (half resolution) uses the *full* branch,
  coarser levels the *coarse* (``_d2``) branch. Boxes are mapped back to original pixels.
  On the half-resolution level, a tile that triggers refinement is also detected at full
  resolution: the four full-resolution tiles starting at its top-left corner in original
  pixels (``(x, y)``, ``(x, y + T)``, ``(x + T, y)``, ``(x + T, y + T)`` for tile side
  ``T``) go through the full branch. The original code only lets *ship* detections
  (class 1) trigger refinement; :attr:`HODNetConfig.refine_classes` keeps that by default.
- Detections of the tiles of a level are merged with a per-class rotated NMS, and then the
  levels are merged the same way.

Tiles are normalised RGB crops padded at the bottom and right with the legacy padding value
(about the ImageNet mean colour).
"""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.data.tiling import sliding_windows
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN
from eosgg.models.detectors.roi_head import Detections
from eosgg.ops.rotated import batched_nms_rotated

__all__ = ["HODNet", "HODNetConfig", "merge_detections"]

# Normalised value of the legacy tile padding (pixels of about (124.2, 116.0, 103.8)).
LEGACY_PADDING = (0.0081917211329, -0.004901960784, 0.0055655449953)


@dataclass(frozen=True)
class HODNetConfig:
    """Tiling and merging settings of HOD-Net inference.

    Attributes:
        tile_size: Side of the square tiles, in pixels of the level being tiled.
        tile_gap: Overlap between neighbouring tiles.
        img_rate_thr: Minimum fraction of a tile that must lie inside the image (see
            :func:`eosgg.data.tiling.sliding_windows`).
        merge_iou: IoU threshold of the per-class rotated NMS merging tiles and levels.
        refine_classes: Classes whose detection on a half-resolution tile triggers its
            full-resolution refinement; ``None`` lets any detection trigger it. The legacy
            code uses ship only (``(1,)``).
        tile_batch_size: Tiles run through a branch at once.
        padding_value: Normalised RGB value of tile padding.
    """

    tile_size: int = 1024
    tile_gap: int = 200
    img_rate_thr: float = 0.6
    merge_iou: float = 0.4
    refine_classes: tuple[int, ...] | None = (1,)
    tile_batch_size: int = 2
    padding_value: tuple[float, float, float] = LEGACY_PADDING


def merge_detections(parts: Sequence[Detections], iou_threshold: float) -> Detections:
    """Merge detections of overlapping tiles with a per-class rotated NMS.

    Args:
        parts: Detections in common image coordinates; at least one.
        iou_threshold: Rotated IoU above which a detection suppresses lower-scoring ones of
            the same class.

    Returns:
        The surviving detections, sorted by decreasing score.
    """
    joined = Detections.cat(parts)
    if len(joined) == 0:
        return joined
    keep = batched_nms_rotated(joined.boxes, joined.scores, joined.labels, iou_threshold)
    return joined.index(keep)


class HODNet(nn.Module):
    """Two-branch, multi-scale oriented detector for very large images.

    Args:
        full: Branch for full-resolution and half-resolution tiles (checkpoint branch ``""``).
        coarse: Branch for quarter-resolution and coarser tiles (checkpoint branch ``"_d2"``).
        config: Tiling and merging settings.
    """

    def __init__(
        self, full: OrientedRCNN, coarse: OrientedRCNN, config: HODNetConfig | None = None
    ) -> None:
        """Store the branches.

        Args:
            full: Branch for full-resolution and half-resolution tiles.
            coarse: Branch for quarter-resolution and coarser tiles.
            config: Tiling and merging settings.
        """
        super().__init__()
        self.full = full
        self.coarse = coarse
        self.config = config or HODNetConfig()

    @torch.no_grad()
    def detect(self, image: torch.Tensor, size_divisor: int = 1) -> Detections:
        """Detect objects in one image of any size.

        Args:
            image: RGB image of shape ``(3, H, W)`` with values in ``[0, 255]``, on any
                device (it is normalised on its device; tiles are moved to the branches'
                device).
            size_divisor: Pad the normalised image with zeros at the bottom and right to a
                multiple of this, like mmdet's ``Pad`` (the legacy SGDet pipeline uses 32).
                Padding changes the pyramid sizes, and an even width enables the
                full-resolution refinement.

        Returns:
            Detections in original image pixels, sorted by decreasing score.
            ``proposal_index`` refers to the proposals of the tile each detection comes from.
        """
        cfg = self.config
        normalised = self._normalise(image)
        if size_divisor > 1:
            pad_h = -normalised.shape[-2] % size_divisor
            pad_w = -normalised.shape[-1] % size_divisor
            normalised = F.pad(normalised, (0, pad_w, 0, pad_h))
        height, width = normalised.shape[-2:]
        if max(height, width) <= cfg.tile_size:
            tiles = self._detect_level(self.full, normalised, scale=1.0, refine_from=None)
            return merge_detections([merge_detections(tiles, cfg.merge_iou)], cfg.merge_iou)

        level_sizes = []
        h, w, longest = height, width, max(height, width)
        while longest > cfg.tile_size:
            h, w, longest = h >> 1, w >> 1, longest >> 1
            level_sizes.append((h, w))
        levels = []
        for level, (_, level_width) in enumerate(level_sizes):
            scale = width / level_width
            small = F.interpolate(normalised[None], scale_factor=1 / scale, mode="bilinear")[0]
            branch = self.full if level == 0 else self.coarse
            refine_from = normalised if scale == 2 else None
            tiles = self._detect_level(branch, small, scale, refine_from)
            levels.append(merge_detections(tiles, cfg.merge_iou))
        return merge_detections(levels, cfg.merge_iou)

    def _normalise(self, image: torch.Tensor) -> torch.Tensor:
        """Normalise an image with the full branch's statistics.

        Args:
            image: ``(3, H, W)`` RGB pixels in ``[0, 255]``.

        Returns:
            ``(3, H, W)`` float32 normalised image on the input's device.
        """
        mean = self.full.pixel_mean[0].to(image.device)
        std = self.full.pixel_std[0].to(image.device)
        return (image.to(torch.float32) - mean) / std

    def _detect_level(
        self,
        branch: OrientedRCNN,
        level_image: torch.Tensor,
        scale: float,
        refine_from: torch.Tensor | None,
    ) -> list[Detections]:
        """Detect on every tile of one pyramid level.

        Args:
            branch: Detector used for the level's tiles.
            level_image: ``(3, h, w)`` normalised level image.
            scale: Original size divided by level size; boxes are scaled by it.
            refine_from: ``(3, H, W)`` normalised original image if triggering tiles must be
                refined at full resolution, else ``None``.

        Returns:
            Per tile (and refinement tile), detections in original image pixels.
        """
        cfg = self.config
        height, width = level_image.shape[-2:]
        windows = sliding_windows(width, height, cfg.tile_size, cfg.tile_gap, cfg.img_rate_thr)
        results: list[Detections] = []
        for batch in _chunks(windows.tolist(), cfg.tile_batch_size):
            starts = [(int(x0), int(y0)) for x0, y0, _, _ in batch]
            for (x0, y0), det in zip(
                starts, self._detect_tiles(branch, level_image, starts), strict=True
            ):
                det = _scale(_shift(det, x0, y0), scale)
                results.append(det)
                if refine_from is not None and self._triggers(det):
                    left, top = int(x0 * scale), int(y0 * scale)
                    size = cfg.tile_size
                    corners = [(left, top), (left, top + size), (left + size, top),
                               (left + size, top + size)]  # fmt: skip
                    for (sx, sy), sub in zip(
                        corners, self._detect_tiles(self.full, refine_from, corners), strict=True
                    ):
                        results.append(_shift(sub, sx, sy))
        return results

    def _triggers(self, det: Detections) -> bool:
        """Whether a half-resolution tile's detections call for full-resolution refinement.

        Args:
            det: Detections of the tile.

        Returns:
            True if any detection has a positive score and (if configured) a trigger class.
        """
        hit = det.scores > 0
        if self.config.refine_classes is not None:
            classes = torch.tensor(self.config.refine_classes, device=det.labels.device)
            hit &= torch.isin(det.labels, classes)
        return bool(hit.any())

    def _detect_tiles(
        self, branch: OrientedRCNN, image: torch.Tensor, starts: Sequence[tuple[int, int]]
    ) -> list[Detections]:
        """Run a branch on tiles cropped from a normalised image.

        Args:
            branch: Detector to run.
            image: ``(3, H, W)`` normalised image.
            starts: Top-left ``(x, y)`` of each tile; tiles past the image are padded.

        Returns:
            Per tile, detections in tile pixels.
        """
        size = self.config.tile_size
        device = branch.pixel_mean.device
        padding = torch.tensor(self.config.padding_value, device=image.device)[:, None, None]
        tiles = []
        for x0, y0 in starts:
            tile = padding.expand(3, size, size).clone()
            crop = image[:, y0 : y0 + size, x0 : x0 + size]
            tile[:, : crop.shape[1], : crop.shape[2]] = crop
            tiles.append(tile)
        return branch.predict(torch.stack(tiles).to(device), [(size, size)] * len(tiles))


def _shift(det: Detections, dx: int, dy: int) -> Detections:
    """Translate detections.

    Args:
        det: Detections.
        dx: Horizontal offset in pixels.
        dy: Vertical offset in pixels.

    Returns:
        Detections with ``cx += dx`` and ``cy += dy``.
    """
    boxes = det.boxes.clone()
    boxes[:, 0] += float(dx)
    boxes[:, 1] += float(dy)
    return Detections(boxes, det.scores, det.labels, det.class_logits, det.proposal_index)


def _scale(det: Detections, scale: float) -> Detections:
    """Scale detections about the origin.

    Args:
        det: Detections.
        scale: Factor applied to centres and sides.

    Returns:
        Scaled detections (unchanged when ``scale == 1``).
    """
    if scale == 1:
        return det
    boxes = det.boxes.clone()
    boxes[:, :2] *= scale
    boxes[:, 2:4] *= math.sqrt(scale * scale)
    return Detections(boxes, det.scores, det.labels, det.class_logits, det.proposal_index)


def _chunks(items: list[list[int]], size: int) -> Iterator[list[list[int]]]:
    """Split a list into consecutive chunks.

    Args:
        items: Items to split.
        size: Chunk length (the last chunk may be shorter).

    Yields:
        Consecutive slices of ``items``.
    """
    for start in range(0, len(items), size):
        yield items[start : start + size]
