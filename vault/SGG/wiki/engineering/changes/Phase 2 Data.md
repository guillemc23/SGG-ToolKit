---
type: engineering
title: "Phase 2 Data"
status: developing
created: 2026-12-20T02:51+01:00
updated: 2026-12-20T02:51+01:00
tags:
  - engineering
  - changelog
  - phase-2
related:
  - "[[Phase 1 Structures and ops]]"
  - "[[STAR Dataset]]"
  - "[[Reference oriented-det]]"
---

# Phase 2: STAR data pipeline (torchgeo-compatible)

**Branch:** `feat/phase-2-data` (stacked on `feat/phase-1-structures-ops`, PR #1) · **Started:**
2026-12-20 02:51 +0100

## Goal

Load STAR scene graphs as **torchgeo-compatible** datasets: `torchgeo.datasets.NonGeoDataset`
subclasses that return torchgeo sample dicts and work with torchgeo's `collate_fn_detection`,
plus the tiling, transforms and collate function the detector and relation heads need.

## Findings that shaped the plan (2026-12-20 02:51 +0100)

The data is at `/mnt/d/star` (already extracted):

- `STAR/STAR/STAR-object/{train,val,test}/`: PNG images (771 / 238 / 264). Train has LabelMe
  JSON and DOTA `labelTxt`, val has `labelTxt` only, and test has no object annotations
  (those are in `STAR_OBJ_TEST_ANO.zip`).
- `STAR/STAR/STAR-relationship/{train,val}/csv`: triplets that reference `(class, group_id)`.
- `STAR_SGG_Annotation.zip`: what the legacy toolkit uses (Visual Genome-style h5 and dicts),
  plus `STAR_objects_v1.json`, `STAR_relationships_v1.json` and `STAR_image_data_v1.json`.

Checks on those files:

| Source | Finding |
| --- | --- |
| `STAR_objects_v1.json` | 219,120 objects (the paper's count), 48 classes. Full-precision float polygons, 4 points each. Counts match `labelTxt` for all 1,009 train and val images. |
| `STAR_relationships_v1.json` | 401,366 triplets over 58 predicates, referencing `object_id` directly; every reference resolves. Includes 516 duplicate triplets and 3 self-relations. Covers all 1,273 images, test included. |
| `STAR-SGG-with-attri.h5` (legacy) | **Lossy**: coordinates are stored at a fixed 1/3 scale (`boxes_2000 × 3`, not `× max(w, h) / 2000`). Centroids are off from the raw polygons by up to about 16 px, and the object order differs from the raw files. |
| Legacy split (`load_graphs`) | Hardcoded index lists: train 771, val 245, test 264. **Val and test share 11 images** (662, 676, 717, 748, 823, 824, 825, 837, 873, 989, 1017), and 4 images (533, 884, 889, 1198) are in no split. |
| Folder split | 771 / 238 / 264, disjoint, covering all 1,273 images. Legacy train equals folder train and legacy test equals folder test. |
| OBB from polygon | Legacy SGG used cv2 `minAreaRect` (`poly2obb_np`). It differs from the longest-edge `poly2obb` (IoU < 0.95) for **17.7%** of objects. It fits the polygons better (mean polygon IoU 0.985 vs 0.981, 1st percentile 0.866 vs 0.817), and a pure-torch version matches cv2's area to within 1.5e-4. Where the two differ, it is only because two orientations give the same area. |

## Decisions

- **Source of truth**: the Visual Genome-style JSONs, not the lossy h5. A Typer CLI converts them
  once into a compact HDF5 cache (`star_sgg.h5`), keeping float64 polygons.
- **Split**: the official folder split (771 / 238 / 264), not the legacy index lists, which leak
  11 test images into val.
- **OBBs**: a pure-torch minimum-area rectangle (`eosgg.ops.obb.poly2obb_min_area`), which matches
  the legacy loader and fits the polygons better.
- **Relations**: duplicates and self-relations are dropped by default (configurable).
- **Indices**: classes 1–48 and predicates 1–58 in the legacy dicts order. Index 0 is
  background, as in torchvision and torchgeo's `collate_fn_detection`.

Recorded as [[ADR-0007 STAR annotation source and split]].

## Planned modules

| Module | Contents |
| --- | --- |
| `eosgg.ops.obb` (addition) | `poly2obb_min_area` |
| `eosgg.data.star_annotations` | Read the VG JSONs into `StarImage` records; write and read the HDF5 cache; official split from the folder layout; vocabularies |
| `eosgg.data.tiling` | Sliding windows (last tile flushed to the edge, `img_rate_thr`), per-window objects by rotated IoF, relation remapping |
| `eosgg.data.star` | `STAR` (whole images) and `STARTiles` (prepared tiles), both `NonGeoDataset` |
| `eosgg.data.transforms` | Sample-dict transforms: flips, rotate 90°, normalise, compose |
| `eosgg.data.collate` | `collate_sgg`, a superset of torchgeo `collate_fn_detection` |
| `eosgg.cli.data` | Typer CLI: `prepare-annotations`, `prepare-tiles` |

### Sample dict (torchgeo keys plus scene-graph keys)

| Key | Shape / dtype | Meaning |
| --- | --- | --- |
| `image` | `(3, H, W)` float32 | RGB, 0–255, as torchgeo DOTA |
| `bbox_xyxy` | `(N, 4)` float32 | enclosing HBB (torchgeo key) |
| `bbox` | `(N, 8)` float32 | OBB corners (torchgeo DOTA oriented key) |
| `bbox_xywha` | `(N, 5)` float32 | le90 OBB, the canonical box for eosgg |
| `label` | `(N,)` int64 | class 1–48 |
| `relation` | `(R, 3)` int64 | `(subject index, object index, predicate 1–58)` |
| `image_id` | `()` int64 | STAR image id |

## Log

- 2026-12-20 02:51 +0100: phase started; data audited; plan and decisions recorded.
