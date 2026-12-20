---
type: engineering
title: "Phase 4b SGDet"
status: developing
created: 2026-12-20T16:04+01:00
updated: 2026-12-20T16:04+01:00
tags:
  - engineering
  - changelog
  - phase-4
related:
  - "[[Phase 4 Relation]]"
  - "[[ADR-0010 SGDet port and legacy tie behaviour]]"
  - "[[HOD-Net]]"
  - "[[RPCM]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# Phase 4b: SGDet with the whole HOD-Net

**Branch:** `feat/phase-4b-sgdet-hbb` (from `feat/phase-4-relation` at `d1eaa10`, while PR #5
is still open) · **Started:** 2026-12-20 15:03 +0100 · **Implemented:** 2026-12-20 16:02 +0100
(not merged yet)

## Goal

Run the published `LOBB_RPCM_SGDet.pth` end to end on a whole STAR image: [[HOD-Net]] detects
the objects, the legacy detection selection and class assignment pick what the relation head
sees, and [[RPCM]] predicts the graph; reproduce the legacy output. Decisions are in
[[ADR-0010 SGDet port and legacy tie behaviour]]. The horizontal-box (HBB) checkpoints were
planned for this phase too and are left for **Phase 4c** (see Open points).

## What the SGDet checkpoint holds (2026-12-20 15:05 +0100)

`LOBB_RPCM_SGDet.pth` is 4.96 GB: `meta`, `state_dict` (4.01 GB of weights) and `optimizer`
(0.96 GB of SGD momentum, useless for inference). By component: relation predictor 1.04 GB,
`backbone` and `backbone_d2` 0.78 GB each, union feature extractor 0.28 GB, `roi_head`,
`roi_head_d2`, the unused `roi_heads.box` feature extractor and the unused relation
`box_feature_extractor` 0.27 GB each, `neck`/`neck_d2` 12 MB each. eosgg keeps both detector
branches for SGDet, so the converted file is 3.1 GB (PredCls / SGCls: 2.0 GB).

## Legacy pipeline as ported

1. **Detection** (`RotatedTwoStageDetector_Mul.batch`): the whole HOD-Net on the
   full-resolution image, normalised and **padded to a multiple of 32** (the `STAR_obb_sgdet.py`
   test pipeline, no resize).
2. **Selection**: per class, detections at or above a score threshold, trying 0.3, 0.2, 0.1,
   0.001 and 0.00001 until at least two classes are present. Kept detections are concatenated
   class by class (class order, score-descending inside a class); rows with an exact zero in
   the first of `cx, cy, w, h` that has one are dropped (a legacy `elif` chain).
3. **Inputs**: object logits are the detector's classifier logits; boxes are rescaled to the
   1024 px input (the same rescale as PredCls).
4. **Pairs**: the SGDet training script sets `filter_method CF_filter` and `Sema_F False`.
   Neither matches a pruning branch, so **no semantic filter and no PPG**: every ordered pair
   is scored (`N · (N − 1)`). The OBB SGDet path therefore does not read ground truth.
5. **RPCM**: refined object logits from the detector logits (a class embedding of
   `softmax(logits)`), class words from a **greedy class NMS** (`nms_per_cls`), 3 graph steps.
6. **Post-processing** (`obj_prediction_nms`, threshold 0.5): the same greedy NMS on the
   refined logits decides the reported classes; object score = refined probability of that
   class. The overlap matrix is upper-triangular, so a chosen box only suppresses boxes with a
   larger index.

## Modules

| Module | Contents |
| --- | --- |
| [[eosgg.models.relation]] (addition: `objects`) | `SGDET_SCORE_THRESHOLDS`, `select_detections`, `greedy_class_nms`, `class_scores` |
| [[eosgg.models.relation]] (addition: SGDet) | `Task` gains `"sgdet"`; `RPCMPredictor(..., nms_boxes=...)`; `RelationHeadConfig.max_pairs=None` skips PPG, `object_nms=0.5`; `RelationHead.forward(..., logits=, nms_boxes=)` |
| [[eosgg.models.detectors]] (addition) | `HODNet.detect(image, size_divisor=1)` pads the normalised image with zeros |
| [[eosgg.models.sgg]] (addition) | `SceneGraphGenerator(..., coarse=, size_divisor=32)`, `.detect(image)`, `forward(image)` for SGDet; both branches converted, saved and loaded |
| [[eosgg.cli]] (addition) | `eosgg sgg convert --task sgdet`, `eosgg sgg predict` on SGDet checkpoints |

## Results

| Check (date) | Reference | Result |
| --- | --- | --- |
| Selection, 5 cases (15:18 +0100) | legacy `batch()` with given detections | **exact** (order, cascade, zero quirk) |
| Greedy class NMS, 3 cases (15:18 +0100) | legacy `obj_prediction_nms`, `nms_per_cls` | **exact** |
| Tiny SGDet head (15:18 +0100) | legacy `ROIRelationHead`, 15 of 20 detections, 210 pairs | features within 7e-6, identical pair ranking |
| Real checkpoint, image 0701, CPU (15:44 +0100) | legacy run in `.venv-legacy` | the same 206 detections **in the same order**, boxes within 2.5e-4 px, scores within 5e-6; same 42,230 pairs; refined logits within 5.8e-5 |
| Same, GPU (15:49 +0100) | same | 205 of 206 detections identical (boxes within 7e-4 px, scores within 1.7e-5); one class-2 detection at 0.43 swaps for one at 0.37 (near tie in the oriented RPN) |
| Relation head on the legacy detections, GPU (15:49 +0100) | same | all 39,800 pairs between non-duplicated detections within 2.1e-5; labels identical outside duplicate copies |

- `eosgg sgg convert --task sgdet`: 22 s, 3.1 GB. `eosgg sgg predict` on 0701 (3384 × 3208,
  206 detections, 42,230 pairs) takes about 20 s; on 0717 (3764 × 3448, 525 detections,
  275,100 pairs) about 200 s: detection 19 s, union features 21 s, RPCM predictor 160 s, with
  44 GB peak GPU memory (WSL spills past the 24 GB card into shared memory) (16:00 +0100).
- Tests: 300 pass in CI conditions (6 local-only tests skip); the 4 real-weight scene graph
  tests pass locally in 68 s (15:50 +0100). ruff and mypy are clean.

## Commits

| Hash | Date | Message |
| --- | --- | --- |
| `e6b1b73` | 2026-12-20 15:09 +0100 | feat: pad hod-net inputs to a size divisor |
| `363ebea` | 2026-12-20 15:18 +0100 | test: dump sgdet fixtures from the legacy env |
| `1ff6944` | 2026-12-20 15:18 +0100 | feat: select sgdet detections and assign classes like the legacy toolkit |
| `0566313` | 2026-12-20 15:18 +0100 | feat: add sgdet to the rpcm predictor and relation head |
| `7977b41` | 2026-12-20 15:18 +0100 | feat: run sgdet with the whole hod-net in the scene graph generator |
| `b78fb9e` | 2026-12-20 15:19 +0100 | feat: convert and predict sgdet checkpoints from the cli |
| `14720be` | 2026-12-20 15:51 +0100 | test: compare sgdet with the real rpcm checkpoint on a test image |
| `e458188` | 2026-12-20 16:02 +0100 | docs: document sgdet in the readme |

The vault commit that records this phase comes after them.

## Deviations and findings

- **Duplicated detections tie.** HOD-Net reports a proposal once per class that passes the
  threshold (3 such pairs on 0701: identical boxes and logits). RPCM gives the copies refined
  probabilities equal to about 1e-6, so which copy the greedy NMS reaches first, and which
  classes the copies end up with, is rounding noise, in the legacy code too. Pairs touching a
  duplicate (564 of 42,230 on 0701) can differ by up to 0.4 in probability. The parity test
  checks the tie and compares everything else.
- **Boxes are reported in image pixels.** The legacy result holds SGDet boxes at the 1024 px
  network scale; eosgg returns the detections in the caller's image pixels, as for PredCls.
- **`torch.cdist` is not exact** for inputs over 25 rows: it uses a matrix-multiplication
  formula that loses about 0.5 px at 2,000 px coordinates. It briefly made GPU boxes look
  quantised to half pixels; the test uses an exact max-abs distance.
- **Dump-script bugs, not toolkit bugs** (15:18–15:29 +0100): the tiny-head dump rounded the
  weights to half precision after running the legacy head instead of before (fixed, then exact);
  mmdet's Swin `train()` returns `None`, so `module.eval()` cannot be chained; the mmrotate
  pipelines must be imported after the legacy stubs are registered.
- Only an unused copy of the legacy NMS file uses 26 classes; the imported one repeats each
  box 48 times (49 with background), as ported.

## Open points

- **HBB checkpoints** (`HBB_swin_L_OBD.pth`, `LHBB_RPCM_{PredCls,SGCls,SGDet}.pth`): a
  horizontal-box HOD-Net, the HBB pair networks (`PPG_HBB`), HBB geometry and union masks.
  The HBB SGDet script uses PPG with ground-truth-matched labels. Proposed as **Phase 4c**.
- **SGDet memory and speed on dense images**: RPCM holds all `N · (N − 1)` pair features at
  once (275,100 × 4096 on 0717). Chunking the pair-wise layers would bring a dense image under
  24 GB; a `perf:` change for later.
- Evaluation (R@K, mR@K, HMR) and training: Phase 5.
