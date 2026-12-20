---
type: module
title: "eosgg.structures.box_list"
status: stable
created: 2026-12-20T02:11+01:00
updated: 2026-12-20T02:45+01:00
tags:
  - engineering
  - module
  - structures
related:
  - "[[ADR-0006 Box coordinate and angle conventions]]"
  - "[[eosgg.ops.obb]]"
  - "[[eosgg.ops.hbb]]"
  - "[[eosgg.ops.rotated]]"
  - "[[Phase 1 Structures and ops]]"
---

# `eosgg.structures.box_list`

**File:** `src/eosgg/structures/box_list.py` (re-exported as `eosgg.structures.BoxList`) ·
**Added:** `66387b2` (2026-12-20 02:11 +0100) · **Tests:** `tests/structures/test_box_list.py`

The container for the boxes of one image plus per-box fields, for both HBBs and OBBs.

## Public API

- `BoxList(boxes, image_size=(width, height), mode="xyxy" | "xywh" | "xywha")`
  - fields: `add_field`, `get_field`, `has_field`, `fields`, `copy_with_fields`
  - geometry: `convert`, `resize`, `flip("horizontal" | "vertical")`, `clip_to_image`, `area`
  - other: `to`, indexing (int, slice, bool mask, index list or tensor), `len`, `is_oriented`
- `cat_boxlists`, `boxlist_iou` (dispatches to HBB or rotated IoU), `boxlist_nms` (optional
  `label_field` for per-class NMS), `remove_small_boxes`

## Changes from the legacy `BoxList`

| Legacy (`maskrcnn_benchmark`) | eosgg | Why |
| --- | --- | --- |
| `TO_REMOVE = 1` pixel-inclusive widths | continuous `x2 - x1` | matches torchvision and mmdet 2.x ([[ADR-0006 Box coordinate and angle conventions]]) |
| `clip_to_image` modifies in place | every method returns a new object | no aliasing surprises |
| arbitrary fields (`is_triplet`, objects with `.resize`) | per-box tensors, first dimension checked | pairwise relation data belongs in scene-graph structures (Phase 2) |
| OBB resize: `w, h × sqrt(rw·rh)` | scale the corners, then `poly2obb` | exact for uniform scaling, better than legacy otherwise |
| `transpose(FLIP_LEFT_RIGHT)` HBB only | `flip()` for HBB and OBB (angle → `-angle`, wrapped to le90) | OBB augmentation |
| `crop` | not ported | patch cropping will live in the Phase 2 data pipeline |

OBBs are not geometrically clipped. With `remove_empty`, the boxes whose centre lies outside
the image are dropped.

## Verification (2026-12-20 02:11 +0100)

20 tests: mode round trips, area, HBB ↔ OBB, resize (HBB per axis, OBB uniform exact), flips
(OBB corners equal the mirrored corners, angles stay in le90), clipping, field alignment under
indexing, concatenation, IoU dispatch, NMS with and without labels for both kinds, small-box
removal.

**mmrotate parity (2026-12-20 02:45 +0100)**: `flip("horizontal")`, `flip("vertical")` and the h+v diagonal
match mmrotate's training flip `RRandomFlip.bbox_flip` (le90) exactly, once the discrete
`W − x − 1` is shifted to eosgg's continuous `W − x` ([[Legacy Environment and MMCV Parity]]). The diagonal flip keeps θ.
