---
type: meta
title: Hot Cache
status: developing
created: 2026-12-19
updated: 2026-12-20T02:45+01:00
tags:
  - meta
  - hot-cache
---

# Recent Context

Navigation: [[index|Wiki index]] · [[overview|Vault overview]] · [[log|Operation history]]

## Last Updated

2026-12-20 02:45 +0100: [[Phase 1 Structures and ops]] is complete and verified against MMCV 1.6.0
([[Legacy Environment and MMCV Parity]]) and on GPU (124 tests). A PR into `gui-dev` is open
for review.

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

- 2026-12-20 02:45 +0100: MMCV parity tests and CUDA tests; [[Reference oriented-det]] lessons; Python 3.13 with
  torch 2.16 + cu132 ([[ADR-0003 Python 3.12 modern stack]] updated).
- 2026-12-20 02:11 +0100: Phase 1 done: [[eosgg.ops.rotated]] (shapely-verified IoU, NMS),
  [[eosgg.ops.roi_align_rotated]] (torchvision-verified), [[eosgg.structures.box_list]], and
  [[ADR-0006 Box coordinate and angle conventions]].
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

- Next: the user reviews and merges the Phase 1 PR into `gui-dev`. Phase 2 (STAR dataset as
  a **torchgeo-compatible** dataset, transforms, large-image patching, scene-graph structure)
  starts on a branch stacked on Phase 1. A copy of the dataset is at `/mnt/d/star`.
- [[STAR Source Discrepancies]]: the project page's RPCM margins, the toolkit method
  count, and HOD-Net HBB 53.7 vs 53.2.
- Possible next step: check the method count against the predictor code in the repo.
- Figs. 9 and 11: the fine panel text was not legible; only captions were used.
