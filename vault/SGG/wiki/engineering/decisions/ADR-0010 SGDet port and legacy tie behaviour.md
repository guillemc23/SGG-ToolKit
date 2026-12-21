---
type: decision
title: "ADR-0010 SGDet port and legacy tie behaviour"
status: accepted
created: 2026-12-20T16:04+01:00
updated: 2026-12-20T16:04+01:00
tags:
  - engineering
  - decision
  - adr
  - relation
related:
  - "[[Phase 4b SGDet]]"
  - "[[ADR-0009 Relation head port and legacy-exact preprocessing]]"
  - "[[ADR-0008 Detector port and checkpoint conversion]]"
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[eosgg.models.relation]]"
  - "[[eosgg.models.sgg]]"
---

# ADR-0010: SGDet port and legacy tie behaviour

**Decided:** 2026-12-20 16:04 +0100 (applied from 15:09 +0100 in the Phase 4b commits)

## Context

The published SGDet checkpoint chains the whole [[HOD-Net]] with [[RPCM]]. Between them the
legacy code selects detections with a score cascade, concatenates them class by class, drops
rows by an `elif` zero check, and assigns classes twice with a greedy class NMS whose overlap
matrix is upper-triangular. The config files disagree on pair pruning: the yaml enables the
semantic filter and PPG, but the SGDet training script overrides them with values that match
no branch. HOD-Net also emits a proposal once per class above the threshold, and those copies
tie in every later score.

The port also raised two questions about earlier choices: why converted checkpoints are
smaller than the published ones, and why eosgg reimplements OpenCV functions bit for bit
instead of depending on `opencv-python-headless`.

## Decision

1. **Follow the code path the script actually runs**: no semantic filter and no PPG in OBB
   SGDet (`RelationHeadConfig.max_pairs=None`), every ordered pair scored. The yaml values are
   not what produced the published numbers.
2. **Port the selection and both NMS passes exactly**, quirks included (`>=` thresholds, the
   always-true cascade check, the zero-column chain, background handling, upper-triangular
   suppression), in [[eosgg.models.relation]] `objects`; each is tested against the legacy
   functions on crafted cases.
3. **Keep both HOD-Net branches** in a converted SGDet checkpoint (3.1 GB) and pad the
   full-resolution detector input to 32, as the SGDet test pipeline does.
4. **Do not invent a tie-break** for duplicated detections. Any rule would agree with the
   legacy run only by chance; the test checks that the copies tie and compares the rest.
5. **Report SGDet boxes in image pixels**, like the other tasks, not at the 1024 px network
   scale of the legacy result.

## On converted file sizes

A published RPCM checkpoint stores training state and unused modules: 0.96 GB of SGD
optimizer momentum, the second HOD-Net branch (1.07 GB, read only by SGDet), an unused
`roi_heads.box` copy and an unused relation box feature extractor (0.27 GB each), the HBB pair
networks and four predictor modules that are never called. `eosgg sgg convert` keeps only the
weights inference reads, in float32 as published, so nothing is lost: 5.0 GB → 2.0 GB
(PredCls, SGCls) or 3.1 GB (SGDet). The parity tests run on the converted files.

## On reimplementing OpenCV

No rule forbids OpenCV: [[ADR-0002 Plain PyTorch without OpenMMLab]] bans OpenMMLab, apex and
compiled extensions we would have to build, and `opencv-python-headless` is a prebuilt wheel.
Avoiding it was a choice made in Phase 4 ([[ADR-0009 Relation head port and legacy-exact preprocessing]]),
for these reasons:

- the published weights are sensitive to the exact pixels: an approximate resize moved
  relation features by 0.7 %, so a replacement had to be exact, not just similar;
- the polygon fill runs on the GPU in one batch (30,000 masks in 0.05 s); the legacy code
  looped over pairs in Python with `cv2.fillPoly` on the CPU;
- one fewer heavy runtime dependency, and no CPU round trip for tensors already on the GPU.

The counter-argument stands: for the once-per-image resize, calling `cv2.resize` would have
been simpler and equally exact. If maintaining the emulation becomes a burden, switching the
resize to OpenCV is a reasonable change; the mask fill should stay in torch for speed.

## Consequences

- With the published weights on test image 0701 (CPU) the 206 detections, their order and all
  42,230 pairs match the legacy run; on GPU one near-tie detection may swap.
- Pairs that touch a duplicated detection can differ from a legacy run by a lot (up to 0.4 in
  probability), in either direction; this is noise in the original pipeline, and evaluation
  numbers will move slightly between runs and devices.
- Dense images make SGDet slow and memory-hungry (all pairs at once); chunking is future
  `perf:` work. HBB checkpoints follow in Phase 4c.
