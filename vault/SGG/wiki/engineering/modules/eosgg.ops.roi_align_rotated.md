---
type: module
title: "eosgg.ops.roi_align_rotated"
status: stable
created: 2026-12-20T02:11+01:00
updated: 2026-12-20T02:45+01:00
tags:
  - engineering
  - module
  - ops
  - obb
related:
  - "[[HOD-Net]]"
  - "[[eosgg.ops.obb]]"
  - "[[Phase 1 Structures and ops]]"
---

# `eosgg.ops.roi_align_rotated`

**File:** `src/eosgg/ops/roi_align_rotated.py` · **Added:** `b450254` (2026-12-20 02:09 +0100) ·
**Tests:** `tests/ops/test_roi_align_rotated.py`

Rotated RoI align, used by the Oriented R-CNN RoI head of [[HOD-Net]]
(`RotatedSingleRoIExtractor` → `RoIAlignRotated(out_size=7, sample_num=2, clockwise=True)` in
`legacy/configs/RSOBB/STAR_obb_*.py`).

## Public API

- `roi_align_rotated(features, rois, output_size, spatial_scale, sampling_ratio=2, aligned=True, clockwise=True)`
  - `features (N, C, H, W)`, `rois (K, 6)` as `(batch_idx, cx, cy, w, h, angle)` → `(K, C, PH, PW)`
- `RoIAlignRotated(nn.Module)` with the same arguments

## Semantics

- This is a vectorised port of the mmcv / detectron2 kernel. Each bin averages
  `sampling_ratio²` bilinear samples. Samples more than one pixel outside the map contribute 0,
  and those within that margin are clamped to the border.
- `clockwise=True` (the default) is the eosgg/le90 angle sense and equals mmcv
  `clockwise=True`. `False` reverses it, like mmcv's default.
- `aligned=False` clamps RoI sides to at least one feature pixel **around the centre**, as in
  mmcv's rotated kernel. torchvision's HBB `roi_align` grows them from the top-left corner
  instead.
- Only `sampling_ratio > 0` is supported; mmcv's adaptive `0` mode would need a different grid
  per RoI.

## Verification (2026-12-20 02:09 +0100)

- Angle 0 vs `torchvision.ops.roi_align`: equal for `aligned` ∈ {True, False}, sampling ∈
  {1, 2, 3} and scale ∈ {1, 0.25}. For `aligned=False` the comparison uses RoIs of at least one
  feature pixel (see above).
- An indicator map of a rotated rectangle gives all ones with `clockwise=True`. The reversed
  sense samples outside the rectangle.
- A half turn (`angle + π`) gives the output flipped in both spatial dimensions.
- `gradcheck` with respect to the features passes.
- CPU timing: 1,024 RoIs, C=256, 7×7, sampling ratio 2: 0.46 s.

## MMCV parity (2026-12-20 02:45 +0100)

All 5 recorded configurations (aligned and unaligned, both rotation senses, sampling 1 and 2,
7×7 and 5×3) match MMCV 1.6.0 `roi_align_rotated` within 6.1e-6 on the outputs and 4.8e-6 on
the feature gradients ([[Legacy Environment and MMCV Parity]]). CUDA matches CPU; the 1,024-RoI case takes 18 ms on GPU.
