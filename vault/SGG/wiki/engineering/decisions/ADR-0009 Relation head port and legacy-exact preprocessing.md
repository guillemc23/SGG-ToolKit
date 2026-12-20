---
type: decision
title: "ADR-0009 Relation head port and legacy-exact preprocessing"
status: accepted
created: 2026-12-20T14:53+01:00
updated: 2026-12-20T16:04+01:00
tags:
  - engineering
  - decision
  - adr
  - relation
related:
  - "[[Phase 4 Relation]]"
  - "[[RPCM]]"
  - "[[PPG Network]]"
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[ADR-0008 Detector port and checkpoint conversion]]"
  - "[[eosgg.models.relation]]"
  - "[[eosgg.models.sgg]]"
---

# ADR-0009: Relation head port and legacy-exact preprocessing

**Decided:** 2026-12-20 14:53 +0100 (applied from 14:24 +0100 in the Phase 4 commits)

## Context

Only RPCM relation weights are published, and they were trained on features produced by the
legacy pipeline: OpenCV resizing, OpenCV polygon filling for the layout masks, mmcv rotated
RoI align, a semantic class-pair filter read from `SF_list.json` and PPG pruning. Small input
differences matter: a `torch.nn.functional.interpolate` resize that differs by one grey level
on some pixels moved relation features by 0.7 %. OpenCV is not allowed in eosgg
([[ADR-0002 Plain PyTorch without OpenMMLab]]). The legacy SGCls path also reads ground-truth
labels in its pair filters, and its graph step uses dense objects × relations matrices.

## Decision

1. **Reproduce OpenCV bit for bit in pure torch** wherever the pretrained weights see its
   output: `fillPoly` ([[eosgg.ops.raster]]) and uint8 bilinear `resize`
   ([[eosgg.ops.resize]]). Both are verified against OpenCV 4.11 in `.venv-legacy`.
2. **Port the pipeline in the legacy order** (rescale to 1024, drop sides under 2 px,
   semantic filter, PPG above 10,000 pairs, union features, RPCM), with legacy quirks kept
   where the weights depend on them (`pair_info`'s `+1` widths).
3. **Derive the allowed class pairs** from the train split of the annotation cache instead of
   shipping `SF_list.json`; the two are identical (145 pairs). The matrix is stored in the
   converted checkpoint.
4. **Make the SGCls ground-truth filter explicit.** In Python, `RelationHead` and
   `SceneGraphGenerator` filter on the *predicted* classes unless `filter_labels` is given;
   `eosgg sgg predict` passes the ground-truth classes by default (`--gt-filter`) to match
   the paper's protocol, and `--no-gt-filter` gives an honest SGCls run.
5. **Replace the dense graph step by an equivalent sparse one** (scatter-adds), tested
   against a dense reference.
6. **One converted file per task.** `eosgg sgg convert` keeps the first HOD-Net branch (the
   only one the relation head reads), the relation head and the class / predicate names; the
   unused `_d2` branch, `roi_heads.box`, the HBB pair networks and four unused predictor
   modules are dropped (5.0 GB → 2.0 GB).

## Consequences

- With the real weights on test image 0701 the predicted labels agree 100 % with legacy and
  probabilities within 7.2e-6; remaining ranking differences are near ties.
- The OpenCV emulations are more code than a call to `interpolate`, and only the shrinking
  resize is exact; enlarging differs on a few pixels by one grey level. STAR images are always
  shrunk to 1024, so this does not affect the published models.
- SGCls results from the CLI follow the paper's protocol, ground-truth leak included, unless
  `--no-gt-filter` is passed; the evaluation phase must report which one was used.
- SGDet needs HOD-Net detections and a whole-image path; it is left for Phase 4b.
- Update 2026-12-20 16:04 +0100: SGDet is done in [[Phase 4b SGDet]]
  ([[ADR-0010 SGDet port and legacy tie behaviour]]), which also discusses the OpenCV choice
  made here and the converted file sizes.
