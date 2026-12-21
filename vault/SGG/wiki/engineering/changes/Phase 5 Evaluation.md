---
type: engineering
title: "Phase 5 Evaluation"
status: developing
created: 2026-12-21T02:23+01:00
updated: 2026-12-21T02:23+01:00
tags:
  - engineering
  - changelog
  - phase-5
  - evaluation
related:
  - "[[ADR-0012 Evaluation scope and legacy metric definitions]]"
  - "[[eosgg.evaluation]]"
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

- OBB PredCls: 264 images, none skipped; prediction took 32 min 35 s (the largest images,
  up to 23,456 × 22,480 px, are slow to read from the Windows drive); scoring took about
  10 s. Every metric is within 0.23 points of the paper, consistent with the different
  ground-truth source.
- Queued at 2026-12-21 02:22 +0100: OBB SGCls, HBB PredCls, and the OBB HOD-Net detection
  mAP (paper: 55.9). Their results are added here as they finish.

## Deviations and open points

- Training (loop, `torch.amp`, DDP, configs) is Phase 6; `legacy/` stays for the parity
  dump scripts.
- The paper used the legacy `.h5` ground truth (boxes rounded at a third of the
  resolution) and its split lists; eosgg uses full-precision annotations and the folder
  split (the same 264 test images). See [[ADR-0007 STAR annotation source and split]].
- SGDet test-split runs are not part of this phase: oriented SGDet scores every pair
  (about 3 minutes and more than 24 GB on the densest images, [[Phase 4b SGDet]]).
