---
type: module
title: "eosgg.data.collate"
status: stable
created: 2026-12-20T03:05+01:00
updated: 2026-12-20T03:05+01:00
tags:
  - engineering
  - module
  - data
  - batching
  - torchgeo
related:
  - "[[eosgg.data.star]]"
  - "[[Phase 2 Data]]"
---

# `eosgg.data.collate`

**File:** `src/eosgg/data/collate.py` · **Added:** `2aa6a94` (2026-12-20 03:00 +0100) · **Tests:**
`tests/data/test_collate.py`

`collate_sgg(batch) -> SceneGraphBatch` is a superset of torchgeo `collate_fn_detection`. It
stacks `image`, `image_id` and `window`, and keeps `bbox_xyxy`, `bbox`, `bbox_xywha`, `label`,
`relation` and `truncated` as per-sample lists. The shared keys are identical to torchgeo's
output (tested). It raises a clear error for images of different sizes: use tiles, or
`batch_size=1` for whole images.
