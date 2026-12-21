---
type: module
title: "eosgg.ops.obb"
status: stable
created: 2026-12-20T02:11+01:00
updated: 2026-12-20T14:55+01:00
tags:
  - engineering
  - module
  - ops
  - obb
related:
  - "[[Phase 4 Relation]]"
  - "[[ADR-0006 Box coordinate and angle conventions]]"
  - "[[eosgg.ops.rotated]]"
  - "[[eosgg.structures.box_list]]"
  - "[[Phase 1 Structures and ops]]"
---

# `eosgg.ops.obb`

**File:** `src/eosgg/ops/obb.py` · **Added:** `15c172e` (2026-12-20 02:03 +0100) · **Tests:**
`tests/ops/test_obb.py`

Conversions for oriented boxes in the le90 convention
([[ADR-0006 Box coordinate and angle conventions]]).

## Public API

| Function | Input → output | Notes |
| --- | --- | --- |
| `norm_angle_le90(angle)` | any shape → same | wraps into `[-π/2, π/2)` |
| `regularize_obb(boxes)` | `(..., 5)` → `(..., 5)` | swaps `w`/`h` when `w < h` (angle + π/2), so `w ≥ h`; same rectangle |
| `obb2corners(boxes)` | `(..., 5)` → `(..., 4, 2)` | corner order as in mmrotate `obb2poly_le90` |
| `obb2poly(boxes)` | `(..., 5)` → `(..., 8)` | flattened corners |
| `poly2obb(polys)` | `(..., 8)` → `(..., 5)` | port of mmrotate `poly2obb_le90`; exact for rectangles |
| `obb2hbb(boxes)` | `(..., 5)` → `(..., 4)` | enclosing `xyxy` box |
| `hbb2obb(boxes)` | `(..., 4)` → `(..., 5)` | tall boxes become `angle = -π/2` with sides swapped |

## Addition: `poly2obb_min_area` (2026-12-20 03:05 +0100)

`poly2obb_min_area(polys)`, added in `49cf152` (2026-12-20 02:53 +0100), fits the
minimum-area rectangle around 4-point polygons in any corner order. It tries the 6 point-pair
directions and regularises the result to le90. It is a pure-torch replacement for mmrotate's
`poly2obb_np` (cv2 `minAreaRect`) and is used for STAR annotations
([[ADR-0007 STAR annotation source and split]]).

- The rectangle area matches cv2 to within 1e-4 on the parity fixture (and 1.5e-4 on 20k real
  STAR polygons). Orientation differs only when two directions give the same area.
- Tested: exact on rectangles, independent of corner order, always encloses the polygon.

- **Any number of points (2026-12-20 14:24 +0100, `9bb3305`).** `poly2obb_min_area` now takes
  `(..., 2K)` coordinates for any `K ≥ 2`, so it also fits the Phase 4 union boxes (the
  rectangle around both boxes' 8 corners, legacy `cv2.minAreaRect`); see
  [[eosgg.models.relation]].

## Legacy source

- `legacy/maskrcnn_benchmark/structures/boxlist_ops.py`: `norm_angle`, `obb2poly_le90`,
  `poly2obb_le90`
- `mmrotate.core` (`poly2obb`, `obb2poly`), which the legacy detector imported

## Verification

- Round trips: `poly2obb(obb2poly(b)) == b` on 200 random le90 boxes (float64),
  `obb2hbb(hbb2obb(x)) == x`.
- The rotation sense is pinned: a quarter turn maps the width axis onto `+y` (down), as in
  mmrotate.
- `obb2hbb` matches the min/max of the corners exactly.
- **MMCV/mmrotate parity (2026-12-20 02:45 +0100)**: `obb2poly`, `poly2obb` (exact and jittered quads),
  `obb2hbb` and `hbb2obb` match mmrotate le90 to within 1e-13 ([[Legacy Environment and MMCV Parity]]). mmrotate's `obb2hbb`
  returns the HBB as an le90 OBB, eosgg's returns `xyxy`. mmrotate's cv2 `poly2obb_np`
  (`minAreaRect`) differs on irregular quads; the choice for STAR is open in Phase 2.
