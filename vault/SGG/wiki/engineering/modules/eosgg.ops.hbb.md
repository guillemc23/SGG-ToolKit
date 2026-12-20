---
type: module
title: "eosgg.ops.hbb"
status: stable
created: 2026-12-20T02:11+01:00
updated: 2026-12-20T02:11+01:00
tags:
  - engineering
  - module
  - ops
  - hbb
related:
  - "[[eosgg.ops.rotated]]"
  - "[[eosgg.structures.box_list]]"
  - "[[Phase 1 Structures and ops]]"
---

# `eosgg.ops.hbb`

**File:** `src/eosgg/ops/hbb.py` · **Added:** `425cf29` (2026-12-20 02:04 +0100) · **Tests:**
`tests/ops/test_hbb.py`

Operators for horizontal `(x1, y1, x2, y2)` boxes on continuous coordinates.

## Public API

| Name | Notes |
| --- | --- |
| `box_iou(boxes1, boxes2, mode="iou" \| "iof", aligned=False)` | `(N, 4)` × `(M, 4)` → `(N, M)`, or `(N,)` when aligned. Replaces mmdet `bbox_overlaps`. |
| `nms`, `batched_nms`, `box_area`, `roi_align` | re-exported from `torchvision.ops` |

## Legacy source

- `mmdet.core.bbox.iou_calculators.bbox_overlaps`, imported in `relation_head/sampling.py`,
  `PPG.py`, `sgg_eval.py` and others
- `legacy/maskrcnn_benchmark/layers/{nms,roi_align}.py`, which wrapped the compiled `_C`
  extension

## Verification

- Pairwise IoU equals `torchvision.ops.box_iou`. Aligned mode equals the diagonal of the
  pairwise result for both modes. IoF of a contained box is 1.

## Notes

- torchvision ships without type information, so mypy treats it as untyped (`d44eb26`).
