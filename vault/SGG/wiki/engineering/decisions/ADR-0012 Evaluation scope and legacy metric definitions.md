---
type: decision
title: "ADR-0012 Evaluation scope and legacy metric definitions"
status: accepted
created: 2026-12-21T02:23+01:00
updated: 2026-12-21T02:23+01:00
tags:
  - engineering
  - decision
  - adr
  - evaluation
related:
  - "[[Phase 5 Evaluation]]"
  - "[[eosgg.evaluation]]"
  - "[[STAR Evaluation Metrics]]"
  - "[[ADR-0006 Box coordinate and angle conventions]]"
  - "[[ADR-0007 STAR annotation source and split]]"
  - "[[ADR-0010 SGDet port and legacy tie behaviour]]"
---

# ADR-0012: Evaluation scope and legacy metric definitions

**Decided:** 2026-12-21 02:23 +0100 (applied from 2026-12-21 01:50 +0100 in the Phase 5 commits)

## Context

The roadmap's Phase 5 bundled the training engine (loop, mixed precision, `torchrun` DDP,
a config system to replace yacs) with the SGG metrics, and ended with deleting `legacy/`.
That is two independent bodies of work, each large enough for its own review.

The STAR metrics are defined by code rather than by the paper alone. The paper names MR@K,
mMR@K and HMR@K ([[STAR Evaluation Metrics]]); the toolkit computes them in
`sgg_eval.py` / `vg_eval.py`, a port of Neural Motifs' graph-constrained recall with
STAR-specific changes and several undocumented behaviours. The detection table uses
mmrotate's `eval_rbbox_map`.

## Decision

1. **Phase 5 is evaluation only.** It ports the scene graph metrics and detection mAP, adds
   `eosgg sgg evaluate` and `eosgg detector evaluate`, and checks the published weights
   against the paper. Training (loop, `torch.amp`, DDP, configs) becomes **Phase 6**.
   `legacy/` stays: the parity dump scripts in `scripts/legacy/` read it.
2. **The metrics reproduce the legacy code, quirks included**, so that results compare
   with the published numbers:
   - one predicate per pair (graph constraint), pairs taken in the given (triple-score)
     order;
   - MR divides recalled ground-truth relations by distinct ground-truth pairs, so a pair
     recalled with two predicates counts twice;
   - mMR averages over **all** predicate classes, absent ones counting 0;
   - images without ground-truth relations or without predicted pairs are skipped, and the
     count is reported (`num_skipped`);
   - HMR@K, which the legacy code never computes, is the harmonic mean of MR@K and mMR@K
     as in the paper.
3. **Default IoU is continuous** ([[ADR-0006 Box coordinate and angle conventions]]).
   `pixel_offset=1` (`--pixel-offset 1`) reproduces the legacy `x2 - x1 + 1` widths for
   horizontal boxes. PredCls and SGCls score the ground-truth boxes, so they cannot change;
   SGDet can, at the margins, but the legacy SGDet evaluation compared boxes at the 1024 px
   network scale while eosgg compares them in image pixels, so an exact SGDet match is not
   possible either way.
4. **Ground truth comes from the eosgg annotation cache** ([[ADR-0007 STAR annotation source and split]]):
   oriented boxes are minimum-area rectangles, horizontal boxes the polygon envelopes
   (`eosgg.data.star.ground_truth_boxes`), all in image pixels, every relation kept (STAR
   has no duplicate rows).
5. **Detection mAP defaults to VOC 2007 (11-point) at IoU 0.5**, mmrotate's default and the
   paper's stated metric; `--mode area` gives the area AP. Equal scores keep their input
   order (the legacy numpy sort was unstable).
6. **Evaluation works on saved predictions**: `predict` writes one file per image
   (resumable with `--skip-existing`, a whole split with `--split`), `evaluate` scores a
   folder and can require it to cover a split exactly. The metric classes take plain
   tensors, so training can call them directly later.

## Consequences

- The metrics match the legacy code exactly on synthetic fixtures that reach every branch
  (see [[eosgg.evaluation]]), so differences on real data come from the models or the
  ground truth, not from the metric.
- The paper's numbers were computed with the legacy `.h5` ground truth and split lists;
  eosgg uses the folder split and full-precision annotations (ADR-0007). Test-split results
  stay comparable (the same 264 images), but small differences are expected.
- The training engine waits for Phase 6; until then eosgg is inference and evaluation only.
- MMCV 1.6's `box_iou_rotated` is wrong for exactly same-shape boxes with collinear edges.
  Real detections never meet that condition, so the published mAPs are not affected, but
  synthetic fixtures must avoid it.
