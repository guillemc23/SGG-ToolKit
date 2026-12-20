---
type: module
title: "eosgg.data.transforms"
status: stable
created: 2026-12-20T03:05+01:00
updated: 2026-12-20T03:05+01:00
tags:
  - engineering
  - module
  - data
  - augmentation
related:
  - "[[Phase 2 Data]]"
  - "[[eosgg.data.star]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# `eosgg.data.transforms`

**File:** `src/eosgg/data/transforms.py` · **Added:** `baf1ad5` (2026-12-20 02:59 +0100) ·
**Tests:** `tests/data/test_transforms.py`

Transforms on sample dicts. Geometric ones move `image` and `bbox_xywha` together and rebuild
`bbox` and `bbox_xyxy`, so the three box keys always agree.

## Public API

| Name | Notes |
| --- | --- |
| `flip(sample, direction)` | `horizontal`, `vertical`, `diagonal`. mmrotate `RRandomFlip` le90 semantics (diagonal keeps θ), continuous `W - x`. |
| `rotate90(sample, k)` | Quarter turns counter-clockwise, like `torch.rot90`; `(x, y) → (y, W - x)`. |
| `RandomFlip(p=0.5, directions=("horizontal",))`, `RandomRotate90(p=0.5)` | random versions |
| `Normalize(mean, std)`, `Compose(transforms)` | |

## Verification (2026-12-20 02:59 +0100)

14 tests:

- the boxes equal the minimum-area rectangle of the transformed corners (IoU > 1 − 1e-4)
- the enclosing HBBs match
- the le90 invariants hold
- a pixel-level check of `rotate90`
- the probability edge cases

The flips match mmrotate's training flip exactly ([[Legacy Environment and MMCV Parity]]).

## Not yet ported

Arbitrary-angle rotation with mmrotate's `filter_border` (drop boxes whose centre leaves the
tile; see [[Reference oriented-det]]) and multi-scale resize. These are detector-training
augmentations, deferred to Phase 3.
