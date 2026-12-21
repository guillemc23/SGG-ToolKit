---
type: module
title: "eosgg.data.star"
status: stable
created: 2026-12-20T03:05+01:00
updated: 2026-12-21T02:23+01:00
tags:
  - engineering
  - module
  - data
  - star
  - torchgeo
related:
  - "[[Phase 5 Evaluation]]"
  - "[[Phase 2 Data]]"
  - "[[eosgg.data.star_annotations]]"
  - "[[eosgg.data.tiling]]"
  - "[[eosgg.data.collate]]"
---

# `eosgg.data.star`

**File:** `src/eosgg/data/star.py` · **Added:** `353bde0` (2026-12-20 02:58 +0100), export
`634c1a8` (03:01) · **Tests:** `tests/data/test_star.py`

torchgeo-compatible datasets: both classes subclass `torchgeo.datasets.NonGeoDataset` and return
torchgeo sample dicts, so they work with torchgeo's `collate_fn_detection`, samplers and
datamodules.

## Public API

| Name | Notes |
| --- | --- |
| `STAR(root, annotations, split="train", transforms=None, load_image=True)` | Whole images. `load_image=False` gives annotations only. |
| `STARTiles(root, annotations, split, size=1024, gap=200, img_rate_thr=0.6, iof_thr=0.1, skip_empty=False, tile_dir=None, transforms=None)` | Sliding-window tiles, indexed when the dataset is created; reads `tile_dir` files or crops from the source image. |
| `export_tiles(dataset, overwrite=False, progress=None, workers=1, compress_level=1)` | Writes every tile PNG, decoding each source image once; `spawn` worker processes (`c164cb0`, `a1c96e5`). |
| `load_rgb(path, window=None)` | `(3, H, W)` float32 in `[0, 255]`; zero-pads windows past the border. Lifts Pillow's pixel limit for the single call. |
| `boxes_sample(boxes, labels, relations)`, `tile_file_name(image_id, window)` | helpers |

## Sample keys

`image (3, H, W) f32` · `bbox_xyxy (N, 4)` · `bbox (N, 8)` (OBB corners, torchgeo `DOTA`
oriented key) · `bbox_xywha (N, 5)` le90, canonical · `label (N,) i64` (from 1) ·
`relation (R, 3) i64` · `image_id ()`. Tiles also have `window (4,)` and `truncated (N,) bool`.
Tile boxes are relative to the tile corner and keep their full extent.

OBBs are `poly2obb_min_area` of the annotated polygons
([[ADR-0007 STAR annotation source and split]]).

## Legacy source

`VGDataset` in `legacy/maskrcnn_benchmark/data/datasets/visual_genome.py`, together with the mmrotate
`CustomDataset` wrappers it used for patches.

## Verification (2026-12-20 03:03 +0100)

- 15 tests: torchgeo base class, sample contents, the window index, tile-relative boxes,
  relation survival, padding, `skip_empty`, prepared-file reading, `collate_fn_detection`
  batching, and export (exported tiles equal crops).
- Real data with the defaults: train 70,383 tiles (45,347 empty), val 32,641 (23,288 empty),
  test 23,702 (14,996 empty). Building the index takes 8.1 s / 4.1 s / 2.7 s. Cropping one tile
  from a source image takes 0.9 s, so prepare tiles before training.

## Whole-image ground truth (Phase 5, 2026-12-21 01:58 +0100, `222ffca`)

`ground_truth_boxes(image, box_type)` returns an annotated image's boxes as le90 minimum-area
rectangles (`"obb"`, the same as a `STAR` sample's `bbox_xywha`) or as the polygons' envelopes
(`"hbb"`, which the legacy horizontal-box models used; they can be smaller than a sample's
`bbox_xyxy`, which encloses the oriented box). It moved here from the scene graph CLI so that
both evaluate commands and `sgg predict` share it.
