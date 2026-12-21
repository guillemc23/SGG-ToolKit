---
type: meta
title: Hot Cache
status: developing
created: 2026-12-19
updated: 2026-12-21T21:48+01:00
tags:
  - meta
  - hot-cache
---

# Recent Context

Navigation: [[index|Wiki index]] · [[overview|Vault overview]] · [[log|Operation history]]

## Last Updated

2026-12-21 11:31 +0100: [[Phase 5 Evaluation]] is implemented on `feat/phase-5-evaluation` (PR #9;
PRs #5-#7 merged). [[eosgg.evaluation]] ports the STAR metrics: MR@K, mMR@K, HMR@K (exact against the
legacy `sgg_eval.py`) and VOC 2007 detection mAP (exact against mmrotate / mmdet). OBB RPCM
PredCls / SGCls and HBB PredCls on the test split are within 0.23 points of the paper
(HMR@1500 50.11 / 37.81 / 48.25); OBB HOD-Net reaches 51.80 mAP vs 55.9. Training moved to Phase 6
([[ADR-0012 Evaluation scope and legacy metric definitions]]). 393 tests pass, plus 13
local-only ones.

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

- 2026-12-21 21:48 +0100: HOD-Net patch-level mAP is 43.76, so the paper did not score
  patches. Pyramid + full-resolution detections merged and scored on whole images give
  54.04 (paper 55.9), with ship, boat, car, airplane and lattice tower within 0.25 points.
  The paper likely detected at full resolution everywhere; the released code refines only
  ship tiles. Next: a test-split run with `refine_classes=None`.
- 2026-12-21 21:23 +0100: patch-level HOD-Net scoring as mmrotate scores a split dataset:
  `detector predict --patches` (full branch on 1024 / 200 px patches, not merged) and
  `detector evaluate` per patch, with ground truth at polygon IoF 0.7 ([[eosgg.ops.polygon]],
  `window_objects` in [[eosgg.data.tiling]]). The test-split run was resumed at 20:57 after a
  reboot (211 of 264 done); the patch mAP is pending.
- 2026-12-21 11:31 +0100: Phase 5 test-split runs finished. Scene graphs match the paper; the
  OBB HOD-Net gives 51.80 vs 55.9 mAP on the same ground truth. The legacy pyramid starts at
  half resolution (full resolution only around ships): adding full-resolution windows gives
  +2.5 mAP on 33 images (airplanes, boarding bridges), not cars. Open: patch-level scoring.
  Next: PR #9 review, then training (Phase 6) and SGDet memory chunking.
- 2026-12-21 02:23 +0100: Phase 5 done for evaluation. `eosgg sgg evaluate`, `eosgg detector
  evaluate`, `predict --split` and `--skip-existing`. MMCV 1.6's rotated IoU is also wrong for
  exactly same-shape boxes with collinear edges (not met by real detections). OBB SGCls, HBB
  PredCls and the HOD-Net mAP test runs were queued at 02:22. Next: training engine (Phase 6),
  SGDet memory chunking.
- 2026-12-20 18:59 +0100: Phase 4c done for HBB. The HBB scripts keep PPG in SGDet (with
  ground-truth-matched labels, a leak reproduced by default in the CLI) and use 4 GCN steps in
  SGCls; HBB SGDet on 0717 takes about 20 s. The tile order bug (row vs column) only showed on
  images with more than four half-resolution tiles. Next: evaluation (Phase 5), SGDet memory
  chunking for dense OBB images.
- 2026-12-20 16:04 +0100: Phase 4b done for OBB SGDet. No pair pruning in SGDet (as the legacy
  script runs); dense images are slow (0717: 525 detections, 275,100 pairs, about 200 s, 44 GB
  peak). Converted checkpoints are smaller because optimizer state and unused modules are
  dropped. Next: HBB checkpoints (Phase 4c), SGDet memory chunking, evaluation (Phase 5).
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

- Next: the user reviews PR #9 (Phase 5). Then training (Phase 6). SGDet on dense images
  needs pair chunking in RPCM (`perf:`).
- HOD-Net mAP gap (51.80 vs 55.9): not patch scoring (43.76). Pyramid + full resolution
  gives 54.04; next is the direct test with `HODNetConfig(refine_classes=None)` on the test
  split (no CLI flag yet). Outputs are in `outputs/eval/` (git-ignored).
- Converted weights (git-ignored): `checkpoints/hodnet_obb_swin_l.pt`, `rpcm_{predcls,sgcls,sgdet}.pt`, from
  `/mnt/d/star/weights/`.
- Dataset: `/mnt/d/star`; cache via `eosgg data prepare-annotations`.
- [[STAR Source Discrepancies]]: the project page's RPCM margins, the toolkit method
  count, and HOD-Net HBB 53.7 vs 53.2.
- Possible next step: check the method count against the predictor code in the repo.
- Figs. 9 and 11: the fine panel text was not legible; only captions were used.
