---
type: module
title: "eosgg.ops.rotated"
status: stable
created: 2026-12-20T02:11+01:00
updated: 2026-12-20T13:58+01:00
tags:
  - engineering
  - module
  - ops
  - obb
related:
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[eosgg.ops.obb]]"
  - "[[STAR Evaluation Metrics]]"
  - "[[Phase 1 Structures and ops]]"
  - "[[Phase 3 Detector]]"
---

# `eosgg.ops.rotated`

**File:** `src/eosgg/ops/rotated.py` · **Added:** `f3567aa` (2026-12-20 02:07 +0100) · **Tests:**
`tests/ops/test_rotated.py`

Rotated-box IoU and NMS in pure PyTorch. This replaces the MMCV CUDA kernels
([[ADR-0002 Plain PyTorch without OpenMMLab]]).

## Public API

| Function | Notes |
| --- | --- |
| `box_iou_rotated(boxes1, boxes2, mode="iou" \| "iof", aligned=False, chunk_pairs=2**18)` | `(N, 5)` × `(M, 5)` → `(N, M)`, or `(N,)` when aligned; differentiable |
| `nms_rotated(boxes, scores, iou_threshold)` | returns kept indices sorted by decreasing score; strict `>` threshold, as in mmcv |
| `batched_nms_rotated(boxes, scores, idxs, iou_threshold)` | per-category NMS |

## How it works

1. **Prune:** only pairs whose enclosing HBBs overlap are evaluated. All other pairs have zero
   intersection, so the pruning is exact.
2. **Local frame:** each pair is shifted into the frame of its first box before its corners
   are built. Subtracting two nearby float32 centres is nearly exact, whereas absolute corners
   on a 30k px image carry about 1e-3 px of rounding error.
3. **Clipping:** the candidate vertices are the corners of each box inside the other (with a
   relative tolerance) plus all 16 edge-edge intersections, 24 at most. Valid points are sorted
   by angle around their centroid, invalid slots collapse onto the first vertex, and the
   shoelace formula gives the area.
4. **NMS:** IoU is computed on candidate pairs only, a compressed adjacency list is built, and
   a greedy pass runs on the CPU. Batched NMS restricts candidate pairs to the same category
   instead of offsetting coordinates per class, which would cost float32 precision on large
   images.

## Legacy source

- `mmcv.ops.box_iou_rotated`, used in `legacy/.../evaluation/vg/sgg_eval.py`, `PPG.py`,
  `relation_head/sampling.py` and the detector wrappers
- `mmcv.ops.nms_rotated`, plus mmrotate `multiclass_nms_rotated` in
  `img_split_bridge_tools.py`, which merges patch detections

## Verification (2026-12-20 02:07 +0100)

| Check | Result |
| --- | --- |
| 40×30 random pairs vs exact `shapely` polygon IoU (float64) | max error below 1e-9 |
| Special cases (identical, swapped-sides quarter turn, 45° octagon, disjoint, touching, contained) | exact |
| Angle-0 boxes vs `eosgg.ops.hbb.box_iou` | equal |
| float32 at 30,000 px vs float64 on the same inputs | max abs error 1.9e-7 (test bound 1e-6) |
| `gradcheck` (aligned, float64) | passes |
| NMS vs brute-force greedy (4 thresholds), vs torchvision NMS on axis-aligned boxes | identical keeps |
| Batched NMS vs per-class NMS | identical |
| CPU timing: 3000×3000 pairwise IoU / NMS | 0.60 s / 0.42 s |

## MMCV parity (2026-12-20 02:45 +0100)

Against MMCV 1.6.0 ([[Legacy Environment and MMCV Parity]]): pairwise IoU within 1.8e-7, IoF 3.6e-7, aligned 6e-8; class-agnostic
and per-class NMS keep lists identical at 4 thresholds. CUDA gives the same results as CPU;
3000×3000 IoU takes 5 ms and NMS of 3000 boxes 6 ms on an RTX PRO 5000.

Note: MMCV's `nms_rotated(labels=...)` ignores the labels, and its CPU kernel uses `>=` while
its CUDA kernel uses `>`. `batched_nms_rotated` reproduces mmrotate's per-class offset trick
and uses `>` everywhere.

## Robustness fixes (Phase 3)

The detector port exercised the IoU on real proposals and exposed two bugs:

- **Near-duplicate boxes (2026-12-20 03:42 +0100, `a5d554d`).** Two float32 boxes a few 1e-5
  px apart got an IoU of 0.33, because edge crossings and inside tests with exact comparisons
  dropped vertices. Crossings are now accepted with `t, u` in `[−1e-5, 1 + 1e-5]`, and the
  inside test tolerates a distance of `1e-5 · (|ab| + |ad|)`. MMCV 1.6 has the same flaw: it
  gives 0.67 on the regression pair, and 213 of 3000 random near-duplicate pairs fall below
  0.999. eosgg now gets every pair above 0.9999.
- **Zero-area boxes (2026-12-20 04:19 +0100, `08b558b`).** With those tolerances, a
  zero-height box got a phantom intersection with its neighbours. Inside NMS that suppressed
  one legacy detection on test image 0717. `_pair_intersection` now caps every intersection at
  the smaller box's area, in the pairwise, aligned and NMS paths, so a degenerate box never
  overlaps anything.

## Open points

- Performance is fine for evaluation and patch merging. A `perf:` follow-up may be needed if
  the detector's training loop calls this heavily on GPU.
- ~~Parity against MMCV outputs~~: done 2026-12-20 02:45 +0100, see [[Legacy Environment and MMCV Parity]].
