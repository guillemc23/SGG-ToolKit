---
type: engineering
title: "Phase 5 Evaluation"
status: developing
created: 2026-12-21T02:23+01:00
updated: 2026-12-21T21:23+01:00
tags:
  - engineering
  - changelog
  - phase-5
  - evaluation
related:
  - "[[ADR-0012 Evaluation scope and legacy metric definitions]]"
  - "[[eosgg.evaluation]]"
  - "[[eosgg.ops.polygon]]"
  - "[[STAR Evaluation Metrics]]"
  - "[[STAR Benchmark Results]]"
  - "[[Phase 4c HBB]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# Phase 5: evaluation

**Branch:** `feat/phase-5-evaluation` (from `gui-dev` at `c068d78`, after PRs #5, #6 and #7
were merged) · **Started:** 2026-12-21 01:41 +0100 · **Implemented:** 2026-12-21 02:23 +0100 (not merged yet)

## Goal

Port the STAR benchmark's metrics without MMCV, MMDetection or MMRotate, check them against
the legacy code, and score the published weights on the test split against the paper.
Training moves to Phase 6 ([[ADR-0012 Evaluation scope and legacy metric definitions]]).

## What the legacy evaluation does (2026-12-21 01:42 +0100)

- `do_vg_evaluation` (`vg_eval.py`) registers recall, no-graph-constraint recall, pair
  accuracy and mean recall, but `evaluate_relation_of_one_image` only fills `SGRecall` and
  `SGMeanRecall`: the reported numbers are R@K and mR@K at K = 1000, 1500, 2000. The paper's
  MR@K and mMR@K are these; HMR@K is computed outside the code.
- STAR changes Neural Motifs' recall: the denominator is the number of distinct
  ground-truth pairs (not relations), so a pair recalled with two predicates counts twice.
- Images without ground-truth relations, and images without predicted pairs, are skipped
  (no recall appended); mR averages over all 58 predicates, absent ones counting 0.
- Horizontal IoU is `boxlist_iou` with `+1` widths; oriented IoU is MMCV's
  `box_iou_rotated`. PredCls and SGCls replace the predicted boxes by the ground truth.
- Detection: mmrotate's `eval_rbbox_map` (VOC 2007 11-point AP at IoU 0.5) for oriented
  boxes; the horizontal-box config asks mmdet for COCO-style `bbox`.

## Commits

| Commit | Time | Change |
| --- | --- | --- |
| `52b413b` | 2026-12-21 01:50 +0100 | `test: dump legacy scene graph metric fixtures` |
| `2c0d560` | 2026-12-21 01:50 +0100 | `feat: add star scene graph metrics (mr, mmr and hmr at k)` |
| `8dbaf43` | 2026-12-21 01:50 +0100 | `feat: predict whole splits and skip existing scene graphs` |
| `66a905e` | 2026-12-21 01:50 +0100 | `feat: evaluate predicted scene graphs from the cli` |
| `222ffca` | 2026-12-21 01:58 +0100 | `refactor: share ground-truth boxes and prediction lookup across clis` |
| `0f5de6c` | 2026-12-21 01:58 +0100 | `test: check rotated iou of same-shape boxes with collinear edges` |
| `ff0e461` | 2026-12-21 01:58 +0100 | `test: dump legacy detection map fixtures` |
| `2cbc3a5` | 2026-12-21 01:58 +0100 | `feat: add detection map matching mmrotate's eval_rbbox_map` |
| `15ee1b8` | 2026-12-21 01:58 +0100 | `feat: evaluate detections from the cli` |
| `494b99c` | 2026-12-21 02:03 +0100 | `perf: compute relation-matching iou once per object pair` |
| `d40ecd1` | 2026-12-21 02:23 +0100 | `docs: document evaluation in the readme` |
| `0e04ff0` | 2026-12-21 11:30 +0100 | `docs: add sgcls, hbb predcls and hod-net test results to readme` |
| `dd1ca67` | 2026-12-21 12:05 +0100 | `feat: add polygon-in-window iof matching mmrotate's split tool` |
| `22dcfae` | 2026-12-21 12:06 +0100 | `feat: assign objects to windows like mmrotate's dota split` |
| `3b099d5` | 2026-12-21 12:06 +0100 | `feat: detect full-resolution patches with hod-net's full branch` |
| `0fe5527` | 2026-12-21 12:08 +0100 | `feat: score hod-net on split patches from the detector cli` |

## Parity with the legacy code

- **Scene graph metrics** (`tests/evaluation/test_sgg_parity.py`): per-image recall
  identical and MR, per-predicate recall and mMR within 1e-12 for PredCls, SGCls and SGDet
  with oriented and horizontal boxes (`pixel_offset=1` for horizontal), at four cut-offs.
- **Detection mAP** (`tests/evaluation/test_detection.py`): per-class AP and mAP within 1e-6
  of `eval_rbbox_map` and `eval_map` in both AP modes, horizontal boxes with and without
  legacy coordinates.
- **MMCV finding:** `box_iou_rotated` is wrong for exactly same-shape boxes with collinear
  edges (0.31 for 0.90); it does not occur with real detections (see
  [[Legacy Environment and MMCV Parity]]).

## Speed (2026-12-21 02:03 +0100)

The first matching computed the IoU of every label-equal (ground truth, prediction)
candidate: dense test images have millions, and scoring 163 PredCls images took 102 s
(2,100 s of CPU). Computing the IoU once per (ground-truth object, predicted object) of the
relations and top pairs (`494b99c`) brought 180 images down to 8 s.

## Results on the STAR test split

Ground truth from the eosgg annotation cache (folder split, full-precision polygons);
default IoU settings; graphs from `eosgg sgg predict --split test` with the converted
published checkpoints, full precision (no TF32), on the RTX PRO 5000 laptop GPU.

| Run | Finished | K = 1500 / 2000: MR | mMR | HMR | Paper MR | Paper mMR | Paper HMR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OBB RPCM PredCls (`LOBB_RPCM_PredCls.pth`) | 2026-12-21 02:22 +0100 | 64.00 / 65.64 | 41.17 / 42.18 | 50.11 / 51.36 | 64.23 / 65.86 | 41.24 / 42.30 | 50.23 / 51.51 |
| OBB RPCM SGCls (`LOBB_RPCM_SGCls.pth`) | 2026-12-21 02:47 +0100 | 51.19 / 52.60 | 29.97 / 30.78 | 37.81 / 38.84 | 51.29 / 52.72 | 30.04 / 30.85 | 37.89 / 38.92 |
| HBB RPCM PredCls (`LHBB_RPCM_PredCls.pth`) | 2026-12-21 03:11 +0100 | 64.17 / 65.61 | 38.66 / 39.61 | 48.25 / 49.40 | 64.27 / 65.67 | 38.73 / 39.70 | 48.33 / 49.48 |

- OBB PredCls: 264 images, none skipped; prediction took 32 min 35 s (the largest images,
  up to 23,456 × 22,480 px, are slow to read from the Windows drive); scoring took about
  10 s. Every metric is within 0.23 points of the paper, consistent with the different
  ground-truth source.
- OBB SGCls (25 min) and HBB PredCls (24 min): 264 images, none skipped, every metric within
  0.12 points of the paper. HBB with `--pixel-offset 1` (legacy `+1` widths) only moves
  HMR@1000 from 46.54 to 46.55.

### HOD-Net detection (2026-12-21 11:31 +0100)

`eosgg detector predict` on the 264 test images (OBB HOD-Net, Swin-L, default settings), then
`eosgg detector evaluate --split test`. A reboot stopped the run at 253 images at about 05:21;
`--skip-existing` finished the last 11 at 11:04 (about 2 h 15 min in all).

- **mAP 51.80** (VOC 2007, IoU 0.5) against the paper's **55.9**; area AP gives 52.00, so the
  AP mode is not the cause.
- The ground truth is not the cause either: the eosgg cache holds the same 43,828 test
  objects, class by class, as the official `STAR_OBJ_TEST_ANO.zip` (labelme JSON).
- No image is capped: the densest (0837) keeps 3,345 detections, and every file reaches the
  0.05 score floor.
- Per class against the paper: car 49.71 vs 66.4, airplane 80.81 vs 89.7, boarding bridge
  49.99 vs 63.1, ship lock 27.27 vs 46.9; truck, bridge, runway and dock are on par or above.
- **Cause, in part: half-resolution inference.** HOD-Net halves large images until they fit
  a tile and runs full-resolution tiles only where a half-resolution tile holds a ship
  ([[Phase 3 Detector]]); eosgg matches the legacy code here. A one-off check on every
  8th test image (33 images, scratch script, not committed) ran the full branch on
  full-resolution 1024 / 200 px windows:

  | 33 test images | Legacy pyramid | Full resolution only | Both, merged (NMS 0.4) |
  | --- | --- | --- | --- |
  | mAP | 56.44 | 46.31 | 58.99 |
  | airplane | 81.07 | 90.20 | 90.18 |
  | boarding bridge | 50.59 | 75.23 | 72.45 |
  | car | 67.83 | 63.62 | 64.50 |

  Full resolution recovers airplanes and boarding bridges but loses the large objects
  (runway, dams) that only the coarse levels see, and does not help cars. The car gap comes
  from a few dense images (car AP is 67.8 on the subset, 49.7 on the whole split), so
  resolution explains part of the gap but not all of it.
- Still open: whether the paper scored 1024 px split patches (mmrotate's `DOTADataset` on
  `test/annfiles/`, as the legacy config suggests) or used another checkpoint. Patch-level
  scoring was added at 12:08 (next section) to test this.

### Patch-level detection scoring (2026-12-21 12:08 +0100)

To score HOD-Net the way mmrotate scores a split dataset, four commits (`dd1ca67`,
`22dcfae`, `3b099d5`, `0fe5527`) reproduce the DOTA split tool's evaluation set without
mmrotate or shapely:

- **Patches:** single scale, 1024 px with a 200 px gap, padded with the split tool's value,
  each run through the full branch alone and not merged (`HODNet.detect_patches`,
  [[eosgg.models.detectors]]; `eosgg detector predict --patches`).
- **Ground truth per patch:** the objects with at least 0.7 of their polygon area inside the
  patch, kept whole (`window_objects`, [[eosgg.data.tiling]]; the IoF is
  [[eosgg.ops.polygon]], checked against shapely).
- **Scoring:** `eosgg detector evaluate` updates the VOC evaluator once per patch, so an
  object that two patches share is counted in both ([[eosgg.cli]]).

The test-split run (`outputs/eval/obb_detector_patches`) started at 12:09. A reboot stopped
it at 211 of 264 images (last file 13:02); it was resumed with `--skip-existing` at 20:57.
Results pending.

## Deviations and open points

- Training (loop, `torch.amp`, DDP, configs) is Phase 6; `legacy/` stays for the parity
  dump scripts.
- The paper used the legacy `.h5` ground truth (boxes rounded at a third of the
  resolution) and its split lists; eosgg uses full-precision annotations and the folder
  split (the same 264 test images). See [[ADR-0007 STAR annotation source and split]].
- SGDet test-split runs are not part of this phase: oriented SGDet scores every pair
  (about 3 minutes and more than 24 GB on the densest images, [[Phase 4b SGDet]]).
