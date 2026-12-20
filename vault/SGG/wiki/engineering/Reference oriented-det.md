---
type: engineering
title: "Reference oriented-det"
status: developing
created: 2026-12-20T02:45+01:00
updated: 2026-12-20T13:58+01:00
tags:
  - engineering
  - reference
  - detector
related:
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[Legacy Environment and MMCV Parity]]"
  - "[[HOD-Net]]"
---

# Reference: oriented-det (DL4EO)

**Recorded:** 2026-12-20 02:45 +0100 · **Source:** https://github.com/DL4EO/oriented-det (read
at commit `411dede`, 2026-12-19; Apache-2.0) · **Status:** read only, no code copied or run

oriented-det is a plain-PyTorch oriented detection framework for aerial imagery (Oriented R-CNN,
Rotated Faster R-CNN, RetinaNet, FCOS, RTMDet, YOLO-OBB; DOTA, HRSC2016, FAIR1M loaders). It was
migrated away from an MMRotate pipeline, which is what eosgg is doing, so its fixes predict
problems we will hit. This note lists them by eosgg phase.

## Phase 1: ops (already handled)

| oriented-det finding | eosgg status |
| --- | --- |
| Its GPU rotated IoU is sampling-based (approximate). Exact Shapely is used for mAP and final NMS. | eosgg's rotated IoU is exact and vectorised on any device, within 1.8e-7 of MMCV ([[Legacy Environment and MMCV Parity]]). |
| A hull-padding bug (an exterior dummy vertex) clamped some IoUs to 1. | eosgg pads by repeating the first vertex, which adds zero area. Covered by the shapely tests. |
| OOM until the chunk budget counted the cross-product tensors, not just the pairs. | `box_iou_rotated(chunk_pairs=...)` chunks pairs after HBB pruning. Revisit the budget in Phase 3 under real proposal counts. |

## Phase 2: data and transforms

- **Diagonal flip keeps θ** (MMRotate `RRandomFlip`, le90). eosgg's h+v flip already does this;
  the parity test checks it.
- **Random rotation drops boxes whose centre leaves the tile** (MMRotate `filter_border`).
- **Window cropping drops boxes whose centre is outside the window.**
- **The last sliding-window tile is flushed to the image edge**, so the right and bottom borders
  are always covered and no tile is padded past the image.
- Decide `poly2obb` (longest edge) vs `minAreaRect` for STAR annotations (see the finding in
  [[Legacy Environment and MMCV Parity]]).

## Phase 3: detector

- **Swin backbone**: torchvision `swin_*().features`, a LayerNorm per output stage, then
  torchvision `FeaturePyramidNetwork` with `LastLevelMaxPool`. Put
  `relative_position_bias_table` (and norms, biases) in the no-weight-decay group.
- **Oriented RoIAlign uses only the first 4 FPN levels**, not the extra max-pool level.
- **RoI regression loss**: Smooth L1 in encoded (delta) space on all 5 channels, normalised
  with MMDet's `avg_factor`.
- **Training-time RPN proposals are not score-filtered** before sampling.
- **RoI target matching uses rotated IoU**, not the HBB IoU of the enclosing boxes.
- Its checkpoints are its own trained weights, not MMRotate conversions, so eosgg still needs
  the planned `convert_weights` CLI for the HOD-Net checkpoints.

### Status after Phase 3 (2026-12-20 13:58 +0100)

| Finding | eosgg |
| --- | --- |
| torchvision Swin `features` + per-stage LayerNorm | **applied** in [[eosgg.models.backbones]], plus mmdet's always-shift behaviour, which oriented-det does not need because it trains its own weights |
| torchvision FPN + `LastLevelMaxPool` | **applied** in [[eosgg.models.necks]] |
| RoIAlign on the first 4 FPN levels | **applied** in [[eosgg.models.detectors]] |
| Converter for MMRotate checkpoints | **done**: [[eosgg.models.convert]] and `eosgg detector convert` |
| No weight decay on the relative-position tables, norms and biases | deferred to training (engine phase) |
| Smooth L1 in delta space with `avg_factor`; unfiltered training proposals; rotated-IoU RoI matching | deferred to training |
| Diagonal flip keeps θ; `filter_border` on rotation | flip done in Phase 2; rotation deferred to training |
| `finest_scale` | oriented-det defaults to 56; HOD-Net was trained with **16**, which eosgg keeps |

## Not adopted

- Its sampling-based GPU IoU: eosgg's exact implementation is already fast on GPU (5 ms for
  3000×3000).
- Its JSON configs and `odet` CLI: eosgg will use dataclasses plus YAML, and Typer
  ([[ADR-0005 Typer for command-line interfaces]]).
