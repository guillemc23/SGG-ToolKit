---
type: module
title: "eosgg.data.star_annotations"
status: stable
created: 2026-12-20T03:05+01:00
updated: 2026-12-20T03:05+01:00
tags:
  - engineering
  - module
  - data
  - star
related:
  - "[[Phase 2 Data]]"
  - "[[ADR-0007 STAR annotation source and split]]"
  - "[[eosgg.data.star]]"
---

# `eosgg.data.star_annotations`

**File:** `src/eosgg/data/star_annotations.py` · **Added:** `2f6ffd0` (2026-12-20 02:55 +0100) ·
**Tests:** `tests/data/test_star_annotations.py`

Reads the STAR Visual Genome-style annotation JSONs, straight from `STAR_SGG_Annotation.zip` or
from a folder, and writes or reads the eosgg HDF5 cache.
[[ADR-0007 STAR annotation source and split]] explains the choice of source.

## Public API

| Name | Notes |
| --- | --- |
| `Vocabulary` | `classes` / `predicates` tuples with `"__background__"` at 0; `class_index`, `predicate_index`, `from_dicts` (legacy dicts order) |
| `StarImage` | `image_id`, `width`, `height`, `split`, `file_name`, `polygons (N, 8) f64`, `labels (N,) i64`, `relations (R, 3) i64` |
| `read_official_split(dataset_root)` | image id → `(split, relative path)` from `STAR-object/{split}/*img*/*.png` |
| `load_star_annotations(annotations, dataset_root, drop_duplicate_relations=True, drop_self_relations=True)` | → `(Vocabulary, list[StarImage])` |
| `write_cache(vocab, images, path)` / `read_cache(path)` | HDF5 cache (version 1) |

## Cache layout (`CACHE_VERSION = 1`)

- `images/`: `image_id`, `width`, `height`, `split` (0/1/2), `file_name`, plus `obj_start`,
  `obj_count`, `rel_start` and `rel_count` offsets into the flat arrays
- `objects/polygon (M, 8) f64` and `objects/label (M,) i64`
- `relations (K, 3) i64`, with image-local object indices
- attributes: `version`, plus `classes` and `predicates` as JSON

## Legacy source

`legacy/maskrcnn_benchmark/data/datasets/visual_genome.py` (`load_info`, `load_graphs`,
`load_image_filenames`). The legacy h5, the fixed `× 6000 / BOX_SCALE` rescale and the
hardcoded split lists are deliberately not ported.

## Verification (2026-12-20 03:03 +0100)

- 8 tests on a synthetic release (`tests/conftest.py`: global object ids, a duplicate, a self
  relation, a skewed quad): dir and zip sources, split, relation filtering, cache round trip.
- Real data: 1,273 images, 219,120 objects and 400,848 relations after filtering. Train 771 /
  203,506, val 238 / 97,641, test 264 / 99,701. Loading the zip takes 3.9 s. The cache is 25.6
  MB and reads in 0.01 s.
