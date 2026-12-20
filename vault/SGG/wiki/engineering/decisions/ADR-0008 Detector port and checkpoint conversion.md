---
type: decision
title: "ADR-0008 Detector port and checkpoint conversion"
status: accepted
created: 2026-12-20T04:12+01:00
updated: 2026-12-20T13:58+01:00
tags:
  - engineering
  - decision
  - adr
  - detector
related:
  - "[[Phase 3 Detector]]"
  - "[[HOD-Net]]"
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[Reference oriented-det]]"
  - "[[eosgg.models.detectors]]"
  - "[[eosgg.models.convert]]"
---

# ADR-0008: Detector port and checkpoint conversion

**Decided:** 2026-12-20 04:12 +0100 (applied from 03:32 +0100 in the Phase 3 commits)

## Context

The STAR toolkit's object detector, [[HOD-Net]], is an mmrotate Oriented R-CNN with a Swin-L
backbone, built twice (branches `""` and `_d2`) and run over an image pyramid by
`RotatedTwoStageDetector_Mul` in `legacy/maskrcnn_benchmark/modeling/detector/
two_stage_RS_multi_12.py`. The published weights (`OBB_swin_L_OBD.pth`, 4.27 GB, 534.3 M
parameters, mmdet 2.26) are the only trained detector we have, so the port must reproduce
them, without mmcv, mmdet or mmrotate ([[ADR-0002 Plain PyTorch without OpenMMLab]]).

## Decision

1. **Port inference first, prove parity, then training.** Phase 3 delivers the inference path,
   the weight converter and parity tests; the training path (assigners, samplers, losses,
   augmentation) comes next.
2. **Reuse torchvision where it is exactly equivalent.** The Swin backbone keeps
   torchvision's module tree and blocks (so torchvision ImageNet weights load), plus one
   LayerNorm per stage output, as [[Reference oriented-det]] does. The FPN is torchvision's
   `FeaturePyramidNetwork` with `LastLevelMaxPool`.
3. **Match mmdet where torchvision differs.** Swin attention always shifts the windows, like
   mmdet; torchvision skips the shift when a map fits in one window, which changes the outputs
   for inputs of about 224 px or less. The converter permutes the patch-merging weights
   (mmdet's `nn.Unfold` order against torchvision's concatenation order).
4. **Classes are background-first** (`0` = background, `1 .. 48` objects, the vocabulary order
   of [[ADR-0007 STAR annotation source and split]]). mmdet puts the background last; the
   converter moves that classifier row and can reorder classes by name. The HOD-Net checkpoint
   happens to use the vocabulary order already.
5. **Detections carry the source proposal's class logits and index**, which the legacy SGG
   models read through the detector's `large=True` path.
6. **Two ways to load the weights**: directly from the mmrotate checkpoint
   (`load_hodnet`, read with `weights_only=True` and `mmap`), or from a converted eosgg
   checkpoint (`eosgg detector convert`) that holds both branches and the class names. The
   architecture (Swin width, depths, heads, window, FPN and RoI widths, classes) is read from
   the tensor shapes, so other checkpoints of the same family load too.
7. **Parity tests at three levels.** A committed fixture (1 MB) of tiny random-weight mmdet /
   mmrotate parts tests every component in CI. Two local-only tests check the real weights:
   one branch on a 512 px crop, and the full pyramid on a whole STAR image, against the
   genuine legacy `simple_test`.
8. **Keep legacy behaviour, make quirks explicit.** HOD-Net refines a half-resolution tile at
   full resolution only when it holds a *ship* (the legacy code reads the class-0 result
   list). This is kept as the default of `HODNetConfig.refine_classes` and can be turned off.

## Consequences

- With the real weights, eosgg reproduces mmrotate to float32 rounding (see the results in
  [[Phase 3 Detector]]).
- The rotated IoU had to be made robust to near-duplicate boxes first; mmcv itself returns
  wrong values for them ([[eosgg.ops.rotated]]).
- The mmdet-style Swin shift costs nothing: the attention is our own function on top of
  torchvision's parameters, using `scaled_dot_product_attention`.
- **Full fp32 by default** (added 2026-12-20 13:54 +0100). TF32 convolutions, which cuDNN
  allows by default, shift HOD-Net scores by about 1e-3. That was enough to add a detection
  at the 0.05 threshold on a test image. `eosgg detector predict` turns TF32 off unless
  `--tf32` is given (1.6× faster: 11 s instead of 18 s per 3764×3448 image).
