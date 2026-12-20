---
type: meta
title: Hot Cache
status: developing
created: 2026-12-19
updated: 2026-12-20T14:56+01:00
tags:
  - meta
  - hot-cache
---

# Recent Context

Navigation: [[index|Wiki index]] · [[overview|Vault overview]] · [[log|Operation history]]

## Last Updated

2026-12-20 14:56 +0100: [[Phase 4 Relation]] is implemented on `feat/phase-4-relation`
(OBB PredCls and SGCls). The published RPCM checkpoints load into [[eosgg.models.sgg]] and
reproduce the legacy predictions on a whole STAR test image (labels 100 %, probabilities within
7.2e-6), thanks to bit-exact ports of OpenCV's resize and polygon fill
([[ADR-0009 Relation head port and legacy-exact preprocessing]]). 280 tests pass, plus 4
local-only real-weight tests. Phase 3 was merged in PR #4.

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

- 2026-12-20 14:56 +0100: Phase 4 done for OBB PredCls / SGCls: [[eosgg.ops.raster]],
  [[eosgg.ops.resize]], [[eosgg.models.relation]], [[eosgg.models.sgg]], `eosgg sgg
  convert/predict`. The legacy SGCls pair filters read ground-truth labels (kept as the CLI
  default, `--no-gt-filter` to disable). Next: SGDet (Phase 4b) and evaluation (Phase 5).
- 2026-12-20 13:58 +0100: Phase 3 done: [[eosgg.models.backbones]], [[eosgg.models.necks]],
  [[eosgg.models.detectors]], [[eosgg.models.convert]], `eosgg detector convert/predict`. Found
  and fixed two rotated-IoU bugs (MMCV shares the near-duplicate one). TF32 is opt-in because it
  shifts scores enough to change detections at the threshold.
- 2026-12-20 03:22 +0100: GitHub Actions CI added (ruff, mypy, pytest, and commit messages on every PR); 03:25 setup-uv pinned to v10.4.2, CI green on PR #3. Phase 3
  (detector) is started on `feat/phase-3-detector`.
- 2026-12-20 03:09 +0100: Phase 2 done. Key finding: only 83.3% of val relations fit in a 1024 px tile, so Phase
  4 needs a whole-image relation path. The legacy val split leaks 11 test images; eosgg uses the
  folder split.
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

- Next: the user reviews the Phase 3 PR (→ `gui-dev`). Then Phase 4: [[PPG Network]] pair
  pruning and [[RPCM]] on top of HOD-Net detections, with a whole-image relation path (only
  83.3% of val relations fit in one tile). Detector training (assigners, losses, rotation
  augmentation) comes with the engine.
- Converted weights: `checkpoints/hodnet_obb_swin_l.pt` (git-ignored, from
  `/mnt/d/star/weights/OBB_swin_L_OBD.pth`).
- Dataset: `/mnt/d/star`; cache via `eosgg data prepare-annotations`.
- [[STAR Source Discrepancies]]: the project page's RPCM margins, the toolkit method
  count, and HOD-Net HBB 53.7 vs 53.2.
- Possible next step: check the method count against the predictor code in the repo.
- Figs. 9 and 11: the fine panel text was not legible; only captions were used.
