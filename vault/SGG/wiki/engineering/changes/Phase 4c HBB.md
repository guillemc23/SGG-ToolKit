---
type: engineering
title: "Phase 4c HBB"
status: developing
created: 2026-12-20T18:59+01:00
updated: 2026-12-20T19:03+01:00
tags:
  - engineering
  - changelog
  - phase-4
  - hbb
related:
  - "[[Phase 4b SGDet]]"
  - "[[Phase 4 Relation]]"
  - "[[ADR-0011 Horizontal-box port and legacy quirks]]"
  - "[[HOD-Net]]"
  - "[[RPCM]]"
  - "[[PPG Network]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# Phase 4c: horizontal-box checkpoints

**Branch:** `feat/phase-4c-hbb` (from `feat/phase-4b-sgdet-hbb` at `c4f1ef1`, while PRs #5 and
#6 are still open) · **Started:** 2026-12-20 17:34 +0100 · **Implemented:** 2026-12-20 18:59 +0100 (not merged
yet)

## Goal

Run the published horizontal-box (HBB) checkpoints in plain PyTorch and reproduce the legacy
toolkit: `HBB_swin_L_OBD.pth` (HOD-Net with Faster R-CNN branches) and
`LHBB_RPCM_{PredCls,SGCls,SGDet}.pth` ([[RPCM]] with the HBB [[PPG Network]]). Decisions are
in [[ADR-0011 Horizontal-box port and legacy quirks]].

## What the checkpoints hold (2026-12-20 17:40 +0100)

- `HBB_swin_L_OBD.pth`: two Faster R-CNN branches (`backbone`, `neck`, `rpn_head`,
  `roi_head`, each also with `_d2`). The RPN regresses 4 deltas per anchor (3 anchors); the
  RoI head is mmdet's `Shared2FCBBoxHead` with a **class-specific** regressor (48 × 4).
  `meta["CLASSES"]` is already in the eosgg vocabulary order.
- `LHBB_RPCM_*.pth`: the same HBB HOD-Net, an unused `roi_heads.box` copy, and
  `roi_heads.relation` with the layout-mask CNN, the RPCM predictor (4096-d object features),
  and two pair-pruning networks: `CF.*` (oriented) and `CF_HBB.*` (horizontal). There are no
  `PPG*` keys: the legacy `PPG_HBB` loads `relation_head/best_model_HBB.pth` when it is built,
  and that file equals `CF_HBB.*` in all three checkpoints (checked 18:34 +0100).

## Legacy pipeline as ported

1. **Detector** (`TwoStageDetector_RS_HBB.simple_test`, `legacy/lib_mmdet`): HOD-Net tiling
   with power-of-two level scales, four tiles per batch (one above 10,000 px), refinement
   triggered only by the last tile of a batch; per-tile `multiclass_nms` (`score_thr` 0.05,
   IoU 0.5, 100 per tile) that also returns the logits and the per-class boxes; levels and
   tiles merged with an exact per-class NMS.
2. **PredCls / SGCls inputs**: the image resized to 1024 px on its long side (mmdet `Resize`,
   ground-truth boxes scaled per axis and clipped), normalised, padded to 32. Ground-truth
   boxes are the polygon envelopes (see ADR-0011).
3. **Pairs**: semantic filter (allowed class pairs), then `PPG_HBB` keeps the 10,000
   lowest-loss pairs when there are more.
4. **Features**: RoI features from the first branch's 2-FC head; union features with
   axis-aligned envelopes and rectangle layout masks; 9-d position encoding with `+1` widths.
5. **RPCM**: 4 GCN steps for PredCls and SGCls, 3 for SGDet.
6. **SGDet** (`batch`): the whole HOD-Net on the full-resolution image padded to 32; score
   cascade 0.3 / 0.2 / 0.1 / 0.001 / 1e-6, class by class; zero-area boxes dropped; labels
   matched to the ground truth (IoU 0.5) for PPG; greedy class NMS over the full overlap of
   the per-class boxes; each reported box is the detection's box for its final class.

## Modules

| Module | Contents |
| --- | --- |
| [[eosgg.ops.hbb]] (addition) | `batched_nms_offset` (mmcv 1.x), `batched_nms_exact` |
| [[eosgg.models.detectors]] (addition) | `TwoStageDetector`, `FasterRCNN`, `RPNHead`, `StandardRoIHead`, `multiclass_nms`, `DeltaXYWHBBoxCoder`, `Detections.boxes_per_class`, `HBB_HODNET` |
| [[eosgg.models.convert]] (addition) | `box_type_of`, `build_detector`, `convert_relation_head(..., box_type)` |
| [[eosgg.models.relation]] (addition) | HBB geometry, PPG features, selection, class NMS, label matching, `RelationHeadConfig.box_type` |
| [[eosgg.models.sgg]] (addition) | HBB detector and relation head; SGDet ground-truth matching |
| [[eosgg.cli]] (addition) | HBB checkpoints in `eosgg detector` and `eosgg sgg` |

## Results

| Check (date) | Reference | Result |
| --- | --- | --- |
| HBB detector components (17:52 +0100) | lib_mmdet RPN, RoI head, box coder, `multiclass_nms` (both sides of the 10,000-box split) | match (`tests/models/test_hbb_detector.py`, committed fixture) |
| `HBB_swin_L_OBD.pth`, one branch (18:03 +0100) | lib_mmdet on one tile | proposals and detections match |
| `HBB_swin_L_OBD.pth`, whole HOD-Net, image 0701, GPU (18:03 +0100) | legacy `simple_test` | the same **169** detections; IoU ≥ 0.99998, scores within 5.8e-6, boxes within 7.3e-4 px, per-class boxes within 9.8e-4 px, logits within 2.5e-4 |
| HBB relation components and tiny heads (18:36 +0100) | legacy `PPG_HBB`, feature extractor, `ROIRelationHead` | layout masks **bit-exact**; geometry, PPG features, pair ranking, union features and predictor outputs match; 16 + 12 tests |
| `LHBB_RPCM_PredCls.pth`, image 0701, GPU (18:53 +0100) | legacy run in `.venv-legacy` | same input tensor and boxes (exact); 129 objects, 16,512 pairs → 11,301 after the semantic filter → the same **10,000** after PPG; predicate scores within 6.8e-6; labels and predicates identical |
| `LHBB_RPCM_SGCls.pth`, image 0701, GPU (18:53 +0100) | same | same 10,000 pairs; predicate scores within 7.3e-6, object scores within 3.4e-6; labels and predicates identical |
| `LHBB_RPCM_SGDet.pth`, selection, image 0717 (18:51 +0100) | legacy `batch()` on the legacy detections | **exact**: 223 detections, per-class boxes, logits, rescaled boxes |
| Same, whole HOD-Net, GPU (18:51 +0100, after `5efd5f4`) | legacy `simple_test` | 347 detections on both sides, 346 identical; one ship box differs (IoU 0.956, scores 0.9931 vs 0.9935); 223 pass the 0.3 threshold on both sides |
| Same, relation head on the legacy detections, GPU (18:53 +0100) | legacy `ROIRelationHead` | identical ground-truth-matched PPG labels; 49,506 pairs → the same 10,000; refined logits within 2.0e-5, predicate scores within 7.6e-6; boxes exact; every predicate identical (3,081 of them are within 1e-3 of a tie) |
| Oriented checkpoints after `5efd5f4` (18:56 +0100) | the Phase 3 / 4 / 4b references | all 6 real-weight tests still pass |

- `eosgg sgg convert`: 15 s for `LHBB_RPCM_PredCls.pth` (2.0 GB), 21 s for
  `LHBB_RPCM_SGDet.pth` (3.1 GB). `eosgg sgg predict`: PredCls on 0701 in 10 s, SGDet on 0717
  in 19 s, both including start-up (18:57 +0100). HBB SGDet is about 10× faster than OBB SGDet
  on 0717 because PPG keeps at most 10,000 pairs.
- Tests: 361 pass in CI conditions, 13 local-only tests skip; the 13 real-weight tests (7 HBB,
  6 OBB) pass locally. ruff and mypy are clean (18:59 +0100).

## Commits

| Hash | Date | Message |
| --- | --- | --- |
| `6f2822c` | 2026-12-20 17:52 +0100 | feat: add mmcv-style and exact batched nms for horizontal boxes |
| `cd2a216` | 2026-12-20 17:52 +0100 | test: dump hbb detector fixtures from the toolkit's lib_mmdet |
| `58cb5cc` | 2026-12-20 17:53 +0100 | feat: add faster r-cnn heads for the hbb hod-net |
| `b8f3086` | 2026-12-20 18:03 +0100 | refactor: share preprocessing and batching between two-stage detectors |
| `09b050d` | 2026-12-20 18:03 +0100 | feat: convert and run the hbb hod-net detector |
| `dc8c9ec` | 2026-12-20 18:36 +0100 | test: dump hbb relation fixtures from the legacy env |
| `e6d5dc2` | 2026-12-20 18:36 +0100 | feat: support horizontal boxes in the relation head |
| `0188f52` | 2026-12-20 18:37 +0100 | tweak: pick hod-net tiling settings from the branches' box type |
| `5079b8a` | 2026-12-20 18:37 +0100 | feat: save per-class boxes from the detector cli for hbb checkpoints |
| `365d3dd` | 2026-12-20 18:37 +0100 | feat: run horizontal-box checkpoints in the scene graph generator |
| `a91feb4` | 2026-12-20 18:37 +0100 | feat: convert and predict horizontal-box scene graphs from the cli |
| `5efd5f4` | 2026-12-20 18:57 +0100 | fix: order sliding windows column by column like the legacy split |
| `b44041e` | 2026-12-20 18:57 +0100 | test: run the hbb sgdet checkpoint dump on a denser image |
| `def32a2` | 2026-12-20 18:57 +0100 | test: compare horizontal-box rpcm checkpoints with the legacy toolkit |
| `5d962a1` | 2026-12-20 18:58 +0100 | docs: document horizontal-box checkpoints in the readme |
| `2f89c74` | 2026-12-20 19:03 +0100 | test: allow cpu-dependent exp rounding in the hbb coder parity test |

The vault commit that records this phase comes after them. `2f89c74` came after the first vault commit: CI on PR #7
(2026-12-20 19:03 +0100) failed `test_coder_decode_matches_mmdet` because one of 1,024 decoded coordinates
differed by 3e-5 (1.2e-5 relative) on the GitHub runners' CPUs (float32 `exp` vector paths);
the test now allows 1e-4 absolute and 3e-5 relative.

## Deviations and findings

- **Tile order matters for the HBB HOD-Net** (found 18:44 +0100, fixed in `5efd5f4`): the
  legacy `get_sliding_window` lists windows column by column; eosgg listed them row by row
  (a deviation noted as harmless in [[Phase 3 Detector]]). With batches of four and a
  refinement trigger read only from the last tile of a batch, the order decides which areas
  are refined at full resolution. Image 0701 has exactly four half-resolution tiles and hid
  it; on 0717 (six tiles) 80 of 347 detections differed. [[eosgg.data.tiling]] now follows
  the legacy order.
- **0701 does not exercise HBB SGDet pruning**: only 100 detections pass 0.3 (9,900 pairs,
  below the PPG budget), so the SGDet fixture uses 0717.
- **Two pair networks per checkpoint.** The relation state dict carries the oriented `CF`
  and the horizontal `CF_HBB`; the converter reads only the one for the box type.
- **The legacy class NMS is not upper-triangular for HBB.** `nms_overlaps` computes the IoU
  of every pair of per-class boxes, so a chosen box suppresses earlier boxes too (the
  oriented NMS of [[Phase 4b SGDet]] only suppresses later ones).
- **`boxes_per_class` keeps the legacy column layout** (column 0 is a copy of class 1); the
  toolkit's `pos_HBB` background-first reorder is applied to the scores only.
- **Ground truth leaks into HBB SGDet.** PPG reads labels matched to the annotations;
  reproduced by default in the CLI, strict in Python (ADR-0011).
- **Dump-script bugs, not toolkit bugs** (18:20–18:40 +0100): the real-weight head was first
  built with 1024-d object features instead of 4096; `maskrcnn_benchmark` was imported before
  the legacy path setup; classes without detections come back as 1-d empty arrays.
- **Commit hygiene** (18:36 +0100): the pre-commit mypy hook also checks untracked test
  files, so committing in dependency order needs not-yet-committed tests kept out of the
  tree; a first attempt bundled several commits into one and was reset (local only, never
  pushed) and redone.

## Open points

- **SGDet memory on dense oriented images** (from [[Phase 4b SGDet]]): still open; HBB SGDet
  avoids it because PPG caps the pairs.
- **Strict HBB SGDet evaluation**: with `--no-gt-filter`, PPG reads predicted labels; whether
  the published numbers used the leak can only be settled by the Phase 5 evaluation.
- **Other relation heads** (Motifs, IMP, GPS-Net, SHA, HetSGG, PE-Net), evaluation (R@K,
  mR@K, HMR) and training: Phase 5 and later.
