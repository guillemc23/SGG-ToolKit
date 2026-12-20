---
type: meta
title: Hot Cache
status: developing
created: 2026-12-19
updated: 2026-12-20T02:02+01:00
tags:
  - meta
  - hot-cache
---

# Recent Context

Navigation: [[index|Wiki index]] · [[overview|Vault overview]] · [[log|Operation history]]

## Last Updated

2026-12-20: Phase 0 of the `eosgg` rewrite ([[Phase 0 Rules and restructure]]). Project
rules are in force, the package skeleton is installed with uv on Python 3.12, and the upstream
code is in `legacy/`.

## Key Recent Facts

- [[STAR Dataset]]: 219,120 objects (48 classes), 400,795 triplets (58 classes),
  1,273 images up to 27,860 × 31,096 px, OBB annotations, 60/20/20 split.
- [[CAC Framework]]: [[HOD-Net]] does detection, [[PPG Network]] prunes pairs, and
  [[RPCM]] predicts relationships.
- HOD-Net with Swin-L reaches 55.9 OBB mAP. RPCM leads on mMR and HMR, for example
  OBB SGCls HMR@1500 = 37.89.
- [[SGG-ToolKit]] needs Python 3.8, torch 1.7.1+cu110, mmcv-full 1.7.1 and mmdet 2.26.0.
  Only RPCM relationship weights are released.

## Recent Changes

- 2026-12-20 02:00 +0100: added the Apache-2.0 LICENSE and two new rules: Typer for CLIs
  ([[ADR-0005 Typer for command-line interfaces]]) and a date and time on every vault entry.
- 2026-12-20: added the engineering section: [[Project Rules]], [[Package Architecture]],
  four ADRs ([[ADR-0002 Plain PyTorch without OpenMMLab]] is the key one) and the Phase 0
  changelog.
- 2026-12-19: second pass read all 11 paper figures (`ingest-star-figures-1`). Added the class
  distribution (car 42.4%, top relationship "parked alongside with" 12.3%) and the
  architecture and qualitative findings.
- Created 13 pages and recorded 6 sources and 16 claims.

## Active Threads

- **In progress (since 2026-12-20 02:02 +0100):** [[Phase 1 Structures and ops]] on branch
  `feat/phase-1-structures-ops`. Rotated IoU is checked against shapely, and RoI align against torchvision.
- [[STAR Source Discrepancies]]: the project page's RPCM margins, the toolkit method
  count, and HOD-Net HBB 53.7 vs 53.2.
- Possible next step: check the method count against the predictor code in the repo.
- Figs. 9 and 11: the fine panel text was not legible; only captions were used.
