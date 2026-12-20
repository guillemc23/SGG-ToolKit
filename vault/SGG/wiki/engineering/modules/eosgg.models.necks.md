---
type: module
title: "eosgg.models.necks"
status: stable
created: 2026-12-20T13:55+01:00
updated: 2026-12-20T13:55+01:00
tags:
  - engineering
  - module
  - models
  - neck
related:
  - "[[Phase 3 Detector]]"
  - "[[eosgg.models.backbones]]"
  - "[[eosgg.models.convert]]"
---

# `eosgg.models.necks`

**File:** `src/eosgg/models/necks/fpn.py` · **Added:** `52b7312` (2026-12-20 03:37 +0100) ·
**Tests:** `tests/models/test_fpn.py`

## Public API

`FPN(in_channels: Sequence[int], out_channels: int)`:
`forward([C2..C5]) -> [P2, P3, P4, P5, P6]`, all with `out_channels` channels, at strides
4 to 64.

## Design

A thin wrapper around torchvision's `FeaturePyramidNetwork` with `LastLevelMaxPool` (P6 is a
stride-2 max-pool of P5), which is what mmdet's `FPN(num_outs=5)` without extra convs does.
Lateral and output convs use Xavier-uniform init, as mmdet. oriented-det made the same choice
([[Reference oriented-det]]).

## Weight conversion

`convert_fpn` in [[eosgg.models.convert]]: `lateral_convs.i.conv` becomes
`fpn.inner_blocks.i.0` and `fpn_convs.i.conv` becomes `fpn.layer_blocks.i.0`.

## Legacy source

`legacy/mmdetection_RS/mmdet/models/necks/fpn.py`.

## Verification

| Check (date) | Result |
| --- | --- |
| Tiny random FPN vs mmdet (2026-12-20 03:37 +0100) | within 1e-4 on every level |
| Real HOD-Net branch 0 (Swin-L + FPN) on a 512 px crop (2026-12-20 03:48 +0100) | within 8e-6 |
