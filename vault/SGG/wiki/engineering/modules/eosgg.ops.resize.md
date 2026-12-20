---
type: module
title: "eosgg.ops.resize"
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
  - "[[eosgg.models.sgg]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# `eosgg.ops.resize`

**File:** `src/eosgg/ops/resize.py` · **Added:** `e323c27` (2026-12-20 14:42 +0100) · **Tests:**
`tests/ops/test_resize.py` (fixture `tests/fixtures/resize_parity_v1.pt`, dumped by `0be726d`)

OpenCV's `cv2.resize(..., INTER_LINEAR)` on uint8 images, in pure torch. The legacy pipeline
resizes every STAR image to a 1024 px long side with mmcv `imrescale`, which calls OpenCV;
`torch.nn.functional.interpolate` differs by one grey level on some pixels, enough to move
relation features by 0.7 %.

## Public API

| Function | Input → output | Notes |
| --- | --- | --- |
| `resize_bilinear_u8(image, size)` | `(C, H, W)` values in `[0, 255]`, any dtype; `size = (h, w)` → `(C, h, w)` uint8 | floating-point inputs are rounded and clamped to `[0, 255]` first |

## Arithmetic (as reproduced)

- Per axis: `pos = float32((d + 0.5) · src / dst − 0.5)`, `first = floor(pos)`,
  `frac = pos − first`; at the borders the index is clamped and `frac = 0`.
- Weights are fixed point: `rint(frac · 2048)` and `rint((1 − frac) · 2048)`.
- Horizontal pass in full integer precision; vertical pass
  `((top >> 4) · b0 >> 16) + ((bottom >> 4) · b1 >> 16)`, then `(+ 2) >> 2`.

## Parity

**Exact when shrinking**, including the real 3384×3208 → 1024×971 case of image 0701. When
enlarging, 0.03–0.24 % of pixels differ by 1 (that path is not reproduced); STAR
images are always shrunk, so this does not reach the published models.
