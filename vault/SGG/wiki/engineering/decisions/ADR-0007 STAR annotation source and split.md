---
type: decision
title: "ADR-0007 STAR annotation source and split"
status: accepted
created: 2026-12-20T02:51+01:00
updated: 2026-12-20T02:51+01:00
tags:
  - engineering
  - decision
  - adr
  - data
related:
  - "[[Phase 2 Data]]"
  - "[[STAR Dataset]]"
  - "[[ADR-0006 Box coordinate and angle conventions]]"
---

# ADR-0007: STAR annotation source, split and OBB derivation

**Decided:** 2026-12-20 02:51 +0100

## Context

STAR ships its annotations in several overlapping forms (see the audit in [[Phase 2 Data]]):

- raw per-image files (LabelMe JSON, DOTA `labelTxt`, relationship CSV)
- Visual Genome-style JSONs (`STAR_objects_v1.json`, `STAR_relationships_v1.json`,
  `STAR_image_data_v1.json`)
- the legacy HDF5 (`STAR-SGG-with-attri.h5`) with its dicts JSON

The legacy loader reads the h5, rescales it by a fixed factor, uses hardcoded split lists and
builds OBBs with cv2 `minAreaRect`.

## Decision

1. **Source**: the Visual Genome-style JSONs. They have full-precision polygons, one id per
   object, relations referencing those ids, and all 1,273 images including test. The dicts JSON
   provides the class and predicate index order, so indices match the legacy checkpoints.
2. **Cache**: a Typer CLI converts them once into an HDF5 cache with float64 polygons. The
   datasets read only the cache.
3. **Split**: the official folder split, train 771 / val 238 / test 264. The legacy lists put 11
   test images in val and leave 4 images out.
4. **OBBs**: a pure-torch minimum-area rectangle, `poly2obb_min_area`, regularised to le90. This
   reproduces the legacy loader (cv2 `minAreaRect`, area equal to within 1.5e-4) and fits the
   polygons better than the longest-edge `poly2obb`.
5. **Relations**: drop duplicate triplets (516) and self-relations (3) by default.

## Consequences

- Val metrics are not directly comparable with legacy val numbers (different images). Test is
  the same 264 images.
- The legacy h5 is not needed at all. Its 1/3-scale quantisation (centroids off by up to about
  16 px) no longer affects training targets.
- `eosgg.ops.obb` exposes both `poly2obb` (mmrotate's longest edge, used by the detector's box
  coders) and `poly2obb_min_area` (annotations).
