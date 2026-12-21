---
type: module
title: "eosgg.data.tiling"
status: stable
created: 2026-12-20T03:05+01:00
updated: 2026-12-21T21:23+01:00
tags:
  - engineering
  - module
  - data
  - tiling
related:
  - "[[Phase 5 Evaluation]]"
  - "[[eosgg.ops.polygon]]"
  - "[[Phase 4c HBB]]"
  - "[[Phase 2 Data]]"
  - "[[eosgg.data.star]]"
  - "[[Reference oriented-det]]"
---

# `eosgg.data.tiling`

**File:** `src/eosgg/data/tiling.py` · **Added:** `795ce6c` (2026-12-20 02:57 +0100) · **Tests:**
`tests/data/test_tiling.py`

Sliding windows over large images, and the part of the scene graph that falls in each one.

## Public API

| Name | Notes |
| --- | --- |
| `window_starts(length, size, gap)` | Offsets with step `size - gap`; the last window is flushed to the edge. |
| `sliding_windows(width, height, size, gap, img_rate_thr=0.6)` | `(K, 4)` int64 `xyxy` windows, column by column (x, then y), like the legacy `get_sliding_window` (row by row until Phase 4c, `5efd5f4`). |
| `tile_scene_graph(boxes, relations, windows, iof_thr=0.1)` | `list[Tile]`: kept object indices, `truncated` flags, relations remapped to tile indices. |
| `Tile` | `window`, `object_index`, `truncated`, `relations` |
| `window_objects(polygons, windows, iof_thr=0.7)` | Per window, the `(n,)` int64 indices of the objects with at least `iof_thr` of their polygon inside it (mmrotate's DOTA split; Phase 5, `22dcfae`). |

Object assignment uses exact rotated IoF (`box_iou_rotated(mode="iof")` against the window as
an OBB). A relation is kept in a tile when **both** endpoints are kept there.

## Legacy source

`get_sliding_window` and `get_window_obj` in
`legacy/maskrcnn_benchmark/modeling/detector/img_split_bridge_tools.py` (from mmrotate's DOTA
split tool). The legacy defaults are 1024 px, gap 200, `img_rate_thr` 0.6 and `iof_thr` 0.1.
The legacy code tiled detection only; carrying relations into tiles is new.

## Verification (2026-12-20 02:57 +0100)

- Windows match the legacy algorithm exactly on 5 image shapes, from 300 px up to 31,096 ×
  27,860 px.
- Object, truncation and relation assignment are checked on hand-built cases.

## Finding: long-range relations (2026-12-20 03:03 +0100)

With 1024 px tiles and a 200 px gap, only **83.3%** of the val relations land in at least one
tile; the rest connect objects too far apart for one tile. Tile-based relation training cannot
see those. Phase 4 must handle them, either with whole-image relation inference on pooled
features (as the legacy PPG/RPCM pipeline does) or with larger context windows.

## Change: legacy window order (Phase 4c, 2026-12-20 18:59 +0100, `5efd5f4`)

`sliding_windows` now lists windows column by column, as `itertools.product(x_start,
y_start)` does in the legacy code; the parity test compares the order, not just the set. The
HBB HOD-Net batches tiles four at a time in this order and checks the refinement trigger only
on the last tile of a batch, so on test image 0717 the row-by-row order refined other areas and
80 of 347 detections differed; with the legacy order 346 are identical. Prepared tile files
are named by their coordinates and stay valid; only the dataset's index order changes.

## Addition: mmrotate split object assignment (Phase 5, 2026-12-21 12:06 +0100, `22dcfae`)

`window_objects` ports `get_window_obj` from mmrotate's DOTA split tool
(`tools/data/dota/split/img_split.py`), for patch-level detection scoring
([[Phase 5 Evaluation]]). An object belongs to every window that holds at least `iof_thr`
(0.7 in mmrotate's split configs) of its **polygon** area, computed by
[[eosgg.ops.polygon]]. The patch annotation keeps the whole object, truncated or not, and
`DOTADataset` (`difficulty=100`) does not ignore truncated objects, so neither does eosgg.

This differs from `tile_scene_graph`, which measures the IoF of the object's minimum-area
**OBB** against the window (`box_iou_rotated(mode="iof")`) at the legacy toolkit's 0.1 and
flags truncated objects. The two answer different questions: training tiles for the
relation pipeline versus mmrotate's evaluation patches.
