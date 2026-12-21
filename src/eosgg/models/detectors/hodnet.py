"""HOD-Net inference on large images: an image pyramid over two detector branches.

A port of ``RotatedTwoStageDetector_Mul.simple_test`` (OBB detector,
``legacy/maskrcnn_benchmark/modeling/detector/two_stage_RS_multi_12.py``) and
``TwoStageDetector_RS_HBB.simple_test`` (HBB detector, ``two_stage_RS_HBB.py``) from the STAR
toolkit. The branches are Oriented R-CNNs or Faster R-CNNs; the two legacy versions differ in
details that :class:`HODNetConfig` exposes (:data:`HBB_HODNET` selects the HBB ones):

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
- Detections of the tiles of a level are merged with a per-class NMS (rotated or
  horizontal, following the box type), and then the levels are merged the same way.
- HBB only: levels halve the image size as floats, so each level is downsampled by an exact
  power of two; tiles run four at a time (one at a time when a side exceeds 10,000 pixels),
  and the legacy code checks the refinement trigger only on the *last* tile of each batch,
  appending the refinement tiles after the batch.

Tiles are normalised RGB crops padded at the bottom and right with the legacy padding value
(about the ImageNet mean colour).

:meth:`HODNet.detect_patches` skips the pyramid: it runs the full branch on every
full-resolution patch of mmrotate's DOTA split and keeps each patch's detections apart, for
patch-level evaluation as mmrotate scores a split dataset.
"""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.data.tiling import sliding_windows
from eosgg.models.detectors.roi_head import Detections
from eosgg.models.detectors.two_stage import TwoStageDetector
from eosgg.ops.hbb import batched_nms_exact
from eosgg.ops.rotated import batched_nms_rotated

__all__ = ["HBB_HODNET", "SPLIT_PADDING", "HODNet", "HODNetConfig", "merge_detections"]

# Normalised value of the legacy tile padding (pixels of about (124.2, 116.0, 103.8)).
LEGACY_PADDING = (0.0081917211329, -0.004901960784, 0.0055655449953)

# RGB pixel value that mmrotate's DOTA split tool pads patches with (BGR (104, 116, 124)).
SPLIT_PADDING = (124.0, 116.0, 104.0)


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
        exact_scales: Halve the level sizes as floats, so level ``k`` is downsampled by
            exactly ``2 ** (k + 1)`` (HBB legacy); otherwise integer sizes are halved and the
            scale is ``W / (W >> (k + 1))`` (OBB legacy).
        refine_last_tile_only: Only the last tile of each batch can trigger the refinement,
            whose tiles are added after the batch (HBB legacy quirk); otherwise every tile
            is checked and refined right after itself.
        large_image_side: Images with a side above this run one tile per batch (HBB legacy:
            10,000, which makes every tile a last tile); ``None`` never does.
    """

    tile_size: int = 1024
    tile_gap: int = 200
    img_rate_thr: float = 0.6
    merge_iou: float = 0.4
    refine_classes: tuple[int, ...] | None = (1,)
    tile_batch_size: int = 2
    padding_value: tuple[float, float, float] = LEGACY_PADDING
    exact_scales: bool = False
    refine_last_tile_only: bool = False
    large_image_side: int | None = None


# Settings of the HBB HOD-Net (``TwoStageDetector_RS_HBB.simple_test``).
HBB_HODNET = HODNetConfig(
    tile_batch_size=4, exact_scales=True, refine_last_tile_only=True, large_image_side=10000
)


def merge_detections(parts: Sequence[Detections], iou_threshold: float) -> Detections:
    """Merge detections of overlapping tiles with a per-class NMS.

    Oriented boxes use the rotated IoU; horizontal boxes the exact (unshifted) horizontal NMS
    of :func:`eosgg.ops.hbb.batched_nms_exact`, like the legacy CPU merge.

    Args:
        parts: Detections in common image coordinates; at least one.
        iou_threshold: IoU above which a detection suppresses lower-scoring ones of the same
            class.

    Returns:
        The surviving detections, sorted by decreasing score.
    """
    joined = Detections.cat(parts)
    if len(joined) == 0:
        return joined
    nms = batched_nms_rotated if joined.boxes.shape[1] == 5 else batched_nms_exact
    return joined.index(nms(joined.boxes, joined.scores, joined.labels, iou_threshold))


class HODNet(nn.Module):
    """Two-branch, multi-scale detector for very large images.

    Args:
        full: Branch for full-resolution and half-resolution tiles (checkpoint branch ``""``).
        coarse: Branch for quarter-resolution and coarser tiles (checkpoint branch ``"_d2"``).
        config: Tiling and merging settings. Defaults to :data:`HBB_HODNET` for
            horizontal-box branches and to ``HODNetConfig()`` for oriented ones.
    """

    def __init__(
        self,
        full: TwoStageDetector,
        coarse: TwoStageDetector,
        config: HODNetConfig | None = None,
    ) -> None:
        """Store the branches.

        Args:
            full: Branch for full-resolution and half-resolution tiles.
            coarse: Branch for quarter-resolution and coarser tiles.
            config: Tiling and merging settings. Defaults to :data:`HBB_HODNET` for
                horizontal-box branches and to ``HODNetConfig()`` for oriented ones.

        Raises:
            ValueError: If the branches predict different box types.
        """
        super().__init__()
        if full.box_type != coarse.box_type:
            raise ValueError("the HOD-Net branches mix box types")
        self.full = full
        self.coarse = coarse
        default = HBB_HODNET if full.box_type == "hbb" else HODNetConfig()
        self.config = config or default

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
            tiles = self._detect_level(
                self.full, normalised, scale=1.0, refine_from=None, batch_size=cfg.tile_batch_size
            )
            return merge_detections([merge_detections(tiles, cfg.merge_iou)], cfg.merge_iou)

        batch_size = cfg.tile_batch_size
        if cfg.large_image_side is not None and max(height, width) > cfg.large_image_side:
            batch_size = 1
        levels = []
        for level, scale in enumerate(self._level_scales(height, width)):
            small = F.interpolate(normalised[None], scale_factor=1 / scale, mode="bilinear")[0]
            branch = self.full if level == 0 else self.coarse
            refine_from = normalised if scale == 2 else None
            tiles = self._detect_level(branch, small, scale, refine_from, batch_size)
            levels.append(merge_detections(tiles, cfg.merge_iou))
        return merge_detections(levels, cfg.merge_iou)

    @torch.no_grad()
    def detect_patches(
        self,
        image: torch.Tensor,
        size: int = 1024,
        gap: int = 200,
        padding: tuple[float, float, float] = SPLIT_PADDING,
    ) -> tuple[torch.Tensor, list[Detections]]:
        """Detect objects in every full-resolution patch of an image, without merging.

        This is how mmrotate scores a detector on a split dataset: the DOTA split tool cuts
        the image into overlapping patches (``img_split.py``, single scale), and each patch,
        no larger than a tile, goes through the *full* branch alone (the small-image path of
        :meth:`detect`). Patches past the image are padded with ``padding``.

        Args:
            image: RGB image of shape ``(3, H, W)`` with values in ``[0, 255]``.
            size: Patch side, in pixels.
            gap: Overlap between neighbouring patches, in pixels.
            padding: RGB pixel value of the padding, before normalisation.

        Returns:
            A tuple ``(windows, detections)``: the ``(K, 4)`` int64 patch windows
            ``(x1, y1, x2, y2)`` from :func:`eosgg.data.tiling.sliding_windows`, and per
            window its detections in original image pixels, sorted by decreasing score.
        """
        cfg = self.config
        normalised = self._normalise(image)
        mean = self.full.pixel_mean.flatten().cpu()
        std = self.full.pixel_std.flatten().cpu()
        fill = ((torch.tensor(padding) - mean) / std).tolist()
        height, width = image.shape[-2:]
        windows = sliding_windows(width, height, size, gap, cfg.img_rate_thr)
        results: list[Detections] = []
        for batch in _chunks(windows.tolist(), cfg.tile_batch_size):
            starts = [(int(x0), int(y0)) for x0, y0, _, _ in batch]
            tiles = self._detect_tiles(self.full, normalised, starts, size, (*fill,))
            results.extend(_shift(det, x0, y0) for (x0, y0), det in zip(starts, tiles, strict=True))
        return windows, results

    def _level_scales(self, height: int, width: int) -> list[float]:
        """Downsampling factor of every pyramid level of a large image.

        Args:
            height: Image height.
            width: Image width.

        Returns:
            One scale (original size over level size) per level, finest first; levels are
            added until the longest side fits in a tile.
        """
        scales = []
        longest = max(height, width)
        if self.config.exact_scales:
            level_width, size = float(width), float(longest)
            while size > self.config.tile_size:
                level_width, size = level_width / 2, size / 2
                scales.append(width / level_width)
            return scales
        level_width_int, size_int = width, longest
        while size_int > self.config.tile_size:
            level_width_int, size_int = level_width_int >> 1, size_int >> 1
            scales.append(width / level_width_int)
        return scales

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
        branch: TwoStageDetector,
        level_image: torch.Tensor,
        scale: float,
        refine_from: torch.Tensor | None,
        batch_size: int,
    ) -> list[Detections]:
        """Detect on every tile of one pyramid level.

        Args:
            branch: Detector used for the level's tiles.
            level_image: ``(3, h, w)`` normalised level image.
            scale: Original size divided by level size; boxes are scaled by it.
            refine_from: ``(3, H, W)`` normalised original image if triggering tiles must be
                refined at full resolution, else ``None``.
            batch_size: Tiles run through the branch at once.

        Returns:
            Per tile (and refinement tile), detections in original image pixels.
        """
        cfg = self.config
        height, width = level_image.shape[-2:]
        windows = sliding_windows(width, height, cfg.tile_size, cfg.tile_gap, cfg.img_rate_thr)
        results: list[Detections] = []
        for batch in _chunks(windows.tolist(), batch_size):
            starts = [(int(x0), int(y0)) for x0, y0, _, _ in batch]
            dets = [
                _scale(_shift(det, x0, y0), scale)
                for (x0, y0), det in zip(
                    starts, self._detect_tiles(branch, level_image, starts), strict=True
                )
            ]
            if refine_from is None:
                results.extend(dets)
                continue
            if cfg.refine_last_tile_only:
                results.extend(dets)
                if self._triggers(dets[-1]):
                    results.extend(self._refine(refine_from, starts[-1], scale))
                continue
            for start, det in zip(starts, dets, strict=True):
                results.append(det)
                if self._triggers(det):
                    results.extend(self._refine(refine_from, start, scale))
        return results

    def _refine(
        self, image: torch.Tensor, start: tuple[int, int], scale: float
    ) -> list[Detections]:
        """Detect at full resolution the four tiles covering a half-resolution tile.

        Args:
            image: ``(3, H, W)`` normalised original image.
            start: Top-left ``(x, y)`` of the half-resolution tile, in level pixels.
            scale: Level scale (2).

        Returns:
            Detections of the four full-resolution tiles, in original image pixels.
        """
        left, top = int(start[0] * scale), int(start[1] * scale)
        size = self.config.tile_size
        corners = [(left, top), (left, top + size), (left + size, top), (left + size, top + size)]
        return [
            _shift(sub, sx, sy)
            for (sx, sy), sub in zip(
                corners, self._detect_tiles(self.full, image, corners), strict=True
            )
        ]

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
        self,
        branch: TwoStageDetector,
        image: torch.Tensor,
        starts: Sequence[tuple[int, int]],
        size: int | None = None,
        padding_value: tuple[float, ...] | None = None,
    ) -> list[Detections]:
        """Run a branch on tiles cropped from a normalised image.

        Args:
            branch: Detector to run.
            image: ``(3, H, W)`` normalised image.
            starts: Top-left ``(x, y)`` of each tile; tiles past the image are padded.
            size: Tile side; defaults to the configured tile size.
            padding_value: Normalised RGB padding; defaults to the configured one.

        Returns:
            Per tile, detections in tile pixels.
        """
        size = size or self.config.tile_size
        fill = padding_value or self.config.padding_value
        device = branch.pixel_mean.device
        padding = torch.tensor(fill, device=image.device, dtype=image.dtype)[:, None, None]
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
        Detections with ``cx += dx`` and ``cy += dy`` (oriented boxes) or both corners moved
        (horizontal boxes, including ``boxes_per_class``).
    """
    boxes = det.boxes.clone()
    offset = torch.tensor([float(dx), float(dy)], device=boxes.device, dtype=boxes.dtype)
    per_class = det.boxes_per_class
    if boxes.shape[1] == 5:
        boxes[:, :2] += offset
    else:
        boxes += offset.repeat(2)
        if per_class is not None:
            per_class = per_class + offset.repeat(2)
    return Detections(
        boxes, det.scores, det.labels, det.class_logits, det.proposal_index, per_class
    )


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
    per_class = det.boxes_per_class
    if boxes.shape[1] == 5:
        boxes[:, :2] *= scale
        boxes[:, 2:4] *= math.sqrt(scale * scale)
    else:
        boxes *= scale
        if per_class is not None:
            per_class = per_class * scale
    return Detections(
        boxes, det.scores, det.labels, det.class_logits, det.proposal_index, per_class
    )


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
