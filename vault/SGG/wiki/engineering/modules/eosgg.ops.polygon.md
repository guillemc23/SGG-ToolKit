---
type: module
title: "eosgg.ops.polygon"
status: stable
created: 2026-12-21T20:58+01:00
updated: 2026-12-21T20:58+01:00
tags:
  - engineering
  - module
  - ops
related:
  - "[[Phase 5 Evaluation]]"
  - "[[eosgg.ops.rotated]]"
  - "[[eosgg.data.tiling]]"
  - "[[eosgg.evaluation]]"
---

# `eosgg.ops.polygon`

**File:** `src/eosgg/ops/polygon.py` · **Added:** `dd1ca67` (2026-12-21 12:05 +0100) · **Tests:**
`tests/ops/test_polygon.py` (against shapely)

The fraction of a convex quadrilateral's area that lies inside an axis-aligned window. This
is the IoF that mmrotate's DOTA split tool (`tools/data/dota/split/img_split.py`,
`bbox_overlaps_iof`) uses to assign objects to patches, computed without shapely. Patch-level
detection scoring needs it ([[eosgg.data.tiling]] `window_objects`, `eosgg detector evaluate`
on `predict --patches` output).

## Public API

| Function | Input → output | Notes |
| --- | --- | --- |
| `polygon_window_iof(polygons, windows)` | `(N, 8)` quads `x1, y1, …, x4, y4` and `(K, 4)` windows `x1, y1, x2, y2` → `(N, K)` IoF in `[0, 1]` | either vertex orientation; integer input gives float64 |

## How it works

- Clipping reuses the helpers of [[eosgg.ops.rotated]] (`_edge_intersections`,
  `_convex_area`): the intersection's vertices are the corners of each shape inside the
  other plus the edge-edge crossings, and its area is that of their convex hull.
- Each pair is computed in the window's own frame, and the polygon area uses the shoelace
  formula relative to the first vertex, so float32 input stays accurate on 30,000 px images.
- Pairs whose enclosing boxes do not overlap with a positive area are 0, as mmrotate prunes
  them. Polygon areas are clipped below at `1e-6` (mmrotate's `eps`). Pairs are processed in
  chunks of 131,072.

## Parity

Matches shapely (mmrotate's own computation, without the pruning) on random convex quads of
both orientations against random windows, on windows inside a quad and quads sharing a
window's edges, and in float32 at large-image coordinates; empty inputs and wrong shapes are
tested too (`dd1ca67`).
