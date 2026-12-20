---
type: engineering
title: "Phase 2 Data"
status: developing
created: 2026-12-20T02:51+01:00
updated: 2026-12-20T03:11+01:00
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
2026-12-20 02:51 +0100 · **Implemented:** 2026-12-20 03:08 +0100 (not merged yet)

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

## Modules (all delivered)

| Module | Contents |
| --- | --- |
| `eosgg.ops.obb` (addition) | `poly2obb_min_area` |
| `eosgg.data.star_annotations` | Read the VG JSONs into `StarImage` records; write and read the HDF5 cache; official split from the folder layout; vocabularies |
| `eosgg.data.tiling` | Sliding windows (last tile flushed to the edge, `img_rate_thr`), per-window objects by rotated IoF, relation remapping |
| `eosgg.data.star` | `STAR` (whole images) and `STARTiles` (prepared tiles), both `NonGeoDataset` |
| `eosgg.data.transforms` | Sample-dict transforms: flips, rotate 90°, normalise, compose |
| `eosgg.data.collate` | `collate_sgg`, a superset of torchgeo `collate_fn_detection` |
| `eosgg.cli` | Typer CLI: `eosgg data prepare-annotations`, `eosgg data prepare-tiles` |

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

Module notes: [[eosgg.data.star_annotations]], [[eosgg.data.tiling]], [[eosgg.data.star]],
[[eosgg.data.transforms]], [[eosgg.data.collate]], [[eosgg.cli]], and the `poly2obb_min_area`
addition in [[eosgg.ops.obb]].

## Results (2026-12-20 03:09 +0100)

- 185 tests pass (Phase 1's 124 plus 61 new), with no warnings. ruff (`D` + `ANN`) and mypy are clean.
- **Annotation cache** from the real zip: 7.4 s end to end, 25.6 MB, reads in 0.01 s. 219,120
  objects; 400,848 relations after dropping 516 duplicates and 3 self-relations (the paper
  reports 400,795).
- **Tiles** (1024 px, gap 200): train 70,383 (45,347 empty), val 32,641 (23,288), test 23,702
  (14,996). Building the index takes 8.1 s / 4.1 s / 2.7 s.
- **Relation coverage**: only 83.3% of val relations fall inside at least one tile. See the
  finding in [[eosgg.data.tiling]]; this is an input for Phase 4.
- **Export**: on the largest val image, PNG level 6 took 0.23 s per tile. Level 1 is about 4×
  faster for about 15% larger files. With 8 workers and `--skip-empty`, export runs at 19.8
  tiles/s (about 36 min and 60 GB for all non-empty tiles). Reading a prepared tile takes 0.04 s,
  against 0.9 s to crop it from a source image.
- **torchgeo**: samples batch with torchgeo's own `collate_fn_detection`. `collate_sgg` gives
  the same layout plus the scene-graph keys. A real batch of 8 tiles with flips and rotations
  loads correctly through a `DataLoader`.

## Commits

| Hash | Date | Message |
| --- | --- | --- |
| `fb1b239` | 2026-12-20 02:52 +0100 | docs: add phase 2 data plan and adr-0007 to vault |
| `487bc38` | 2026-12-20 02:52 +0100 | chore: add torchgeo dependency |
| `49cf152` | 2026-12-20 02:53 +0100 | feat: add min-area rectangle fit for polygons |
| `fee2766` | 2026-12-20 02:55 +0100 | dev: name test modules by path in mypy |
| `3bcac7c` | 2026-12-20 02:55 +0100 | dev: treat h5py as untyped in mypy |
| `2f6ffd0` | 2026-12-20 02:55 +0100 | feat: add star annotation loader and hdf5 cache |
| `795ce6c` | 2026-12-20 02:57 +0100 | feat: add sliding-window tiling for images and scene graphs |
| `353bde0` | 2026-12-20 02:58 +0100 | feat: add torchgeo-compatible star and star tiles datasets |
| `baf1ad5` | 2026-12-20 02:59 +0100 | feat: add scene-graph sample transforms |
| `2aa6a94` | 2026-12-20 03:00 +0100 | feat: add scene-graph batch collate function |
| `0b34797` | 2026-12-20 03:00 +0100 | chore: make typer a runtime dependency |
| `634c1a8` | 2026-12-20 03:01 +0100 | feat: add tile image export for star tiles |
| `afff724` | 2026-12-20 03:02 +0100 | test: share the mini star fixture across test folders |
| `ecc7a79` | 2026-12-20 03:02 +0100 | feat: add eosgg cli with data preparation commands |
| `9757da7` | 2026-12-20 03:03 +0100 | chore: ignore processed data outputs |
| `c164cb0` | 2026-12-20 03:08 +0100 | perf: parallelise tile export and use fast png compression |
| `30f242e` | 2026-12-20 03:08 +0100 | docs: document star data preparation in readme |
| `901460f` | 2026-12-20 03:09 +0100 | docs: record phase 2 data modules, results and findings in vault |
| `f4235ad` | 2026-12-20 03:09 +0100 | docs: format readme code example with ruff |
| `a1c96e5` | 2026-12-20 03:10 +0100 | fix: spawn tile export workers instead of forking |

The vault commit that records this table comes after the last hash above.

## Deviations and findings

- **Tile annotations are not stored on disk.** `STARTiles` computes them from the cache when
  the dataset is created (a few seconds), so `size`, `gap`, `iof_thr` and `skip_empty` can change
  without re-preparing. Only tile *pixels* are exported, and the dataset falls back to cropping
  the source image when a tile file is missing.
- **Tile boxes keep their full extent**, even where they stick out of the tile, and are flagged
  in `truncated`. They are not clipped to polygons, as mmrotate's split tool did.
- **Typer moved to the runtime dependencies**, because the package now ships the `eosgg`
  console script.
- **mypy now uses `explicit_package_bases`**, so test helpers in `tests/conftest.py` can be
  imported by path.
- **Export workers use `spawn`**, not `fork`: forking a process that already runs torch threads
  can deadlock, and Python 3.13 warns about it (`a1c96e5`).
- **ruff also formats Python blocks in Markdown**, but the pre-commit hook only sees `.py`
  files. `uv run ruff format --check` caught the README example (`f4235ad`).
- **Arbitrary-angle rotation and multi-scale resize** are deferred to Phase 3 (detector
  augmentation).

## Still open

- Long-range relations (16.7% of val) need a whole-image path in Phase 4.
- The tile export has not been run for the whole dataset (about 36 min for non-empty tiles).
  That is left to the user's machine and disk.
- The test split's object annotations in `STAR_OBJ_TEST_ANO.zip` were not needed: the VG JSONs
  already cover the test images. Cross-checking the two is optional.

## Log

- 2026-12-20 02:51 +0100: phase started; data audited; plan and decisions recorded.
- 2026-12-20 03:03 +0100: all modules implemented; real-data checks run.
- 2026-12-20 03:09 +0100: export performance tuned; README and vault updated; PR into the Phase 1 branch
  opened.
