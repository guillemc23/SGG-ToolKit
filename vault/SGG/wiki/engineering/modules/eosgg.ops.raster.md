---
type: module
title: "eosgg.ops.raster"
status: stable
created: 2026-12-20T14:53+01:00
updated: 2026-12-20T14:53+01:00
tags:
  - engineering
  - module
  - ops
related:
  - "[[Phase 4 Relation]]"
  - "[[ADR-0009 Relation head port and legacy-exact preprocessing]]"
  - "[[eosgg.models.relation]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# `eosgg.ops.raster`

**File:** `src/eosgg/ops/raster.py` · **Added:** `2cc1d7f` (2026-12-20 14:29 +0100) · **Tests:**
`tests/ops/test_raster.py` (fixture `tests/fixtures/raster_parity_v1.pt`)

Polygon rasterisation that reproduces OpenCV's `cv2.fillPoly` bit for bit, batched, on CPU or
GPU. The RPCM layout masks (two 27×27 masks per pair, `roi_relation_feature_extractors.py`)
were made with `fillPoly`, and the pretrained `rect_conv` expects exactly those pixels.

## Public API

| Function | Input → output | Notes |
| --- | --- | --- |
| `fill_poly(points, size)` | `(N, K, 2)` int64 vertices → `(N, size, size)` bool | one polygon per item, any `K ≥ 1`, vertices may lie off the canvas |

## How OpenCV fills (as reproduced)

- **Outline:** each edge is clipped to the canvas with Cohen–Sutherland (`clipLine`, C
  truncating double arithmetic; end points are updated even when clipping fails) and drawn
  with 8-connected Bresenham from left to right.
- **Interior:** scanline spans in 16.16 fixed point. An edge leaving the canvas takes its
  `x` from the clipped end points (no half-pixel offset); its rows come from the clipped end
  points only if their `y` differ, otherwise from the original rows. Slopes use truncating
  division; each row fills between consecutive sorted crossings `a, b` from
  `(a + 0xFFFF) >> 16` to `b >> 16`.

## Parity

Exact against OpenCV 4.11 (`.venv-legacy`) on 80,000 random boxes and 30,008 polygons,
including off-canvas and degenerate ones, on CPU and GPU (2026-12-20 14:29 +0100). Speed:
about 1 s for 30,000 polygons on CPU, 0.05 s on the GPU.
