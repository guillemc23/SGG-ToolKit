---
type: engineering
title: "Phase 4 Relation"
status: developing
created: 2026-12-20T14:02+01:00
updated: 2026-12-20T16:04+01:00
tags:
  - engineering
  - changelog
  - phase-4
related:
  - "[[Phase 3 Detector]]"
  - "[[PPG Network]]"
  - "[[RPCM]]"
  - "[[ADR-0009 Relation head port and legacy-exact preprocessing]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# Phase 4: pair pruning (PPG) and the RPCM relation head

**Branch:** `feat/phase-4-relation` (from `gui-dev` at `202053a`) · **Started:**
2026-12-20 14:02 +0100 · **Implemented:** 2026-12-20 14:50 +0100 (not merged yet)

## Goal

Run the STAR toolkit's relation model, [[RPCM]] with [[PPG Network]] pair pruning, from its
published checkpoints in the **PredCls** (given boxes and labels) and **SGCls** (given boxes,
predicted labels) settings, without mmcv or OpenCV, and reproduce the legacy predictions.
Decisions are in [[ADR-0009 Relation head port and legacy-exact preprocessing]].

## What the checkpoints hold (2026-12-20 14:05 +0100)

- `LOBB_RPCM_PredCls.pth` and `LOBB_RPCM_SGCls.pth` (about 5.0 GB each, mmcv 1.6 metadata):
  a full copy of [[HOD-Net]] (`backbone`, `neck`, `rpn_head`, `roi_head`, each also with
  `_d2`), an unused `roi_heads.box` copy, and `roi_heads.relation`.
- `roi_heads.relation` holds the layout-mask CNN (`union_feature_extractor.rect_conv`), the
  OBB pair-pruning network twice (`CF.*` and `PPG.*`, identical, and equal to
  `legacy/.../relation_head/best_model_OBB.pth`, which `PPG.py` loads when it is built), HBB
  variants (`CF_HBB`, `PPG_HBB`, unused for OBB) and the RPCM predictor. Four predictor
  modules are never called: `project_head2`, `linear_rel_rep2`, `norm_rel_rep2`, `linear_pred`.
- The relation head reads the RoI features of the **first** detector branch only, through its
  shared 2-FC box head (4096-d).
- `meta["CLASSES"]` is already in the eosgg vocabulary order (checked).

## Legacy pipeline as ported

1. The image is rescaled so its long side is 1024 (mmcv `imrescale`, OpenCV bilinear on
   uint8), normalised and padded to a multiple of 32; boxes scale per axis, box sides by the
   geometric mean of the two factors.
2. Objects with a side under 2 px are dropped by the legacy DOTA loader (`--min-side 2`).
3. All ordered pairs; then the **semantic filter** keeps pairs whose (subject class, object
   class) occurred in training (145 combinations). In SGCls the legacy filter reads the
   **ground-truth** labels.
4. **PPG** runs only when more than 10,000 pairs remain and keeps the 10,000 best (lowest
   reconstruction error), best first.
5. Per pair: union box (minimum-area rectangle around both boxes' corners), rotated RoI align
   on the first four FPN levels, shared box head; two 27×27 layout masks (OpenCV `fillPoly`)
   through `rect_conv`; geometric encodings (`obb_info`, `box_info`, `pair_info`).
6. RPCM: pairwise features, a graph over objects and relations (4 steps in PredCls, 3 in
   SGCls), predicate logits; in SGCls also object logits from the detector's classifier.
7. Triplet score = subject score × object score × best predicate probability, sorted.

## Modules

| Module | Contents |
| --- | --- |
| [[eosgg.ops.raster]] | `fill_poly`: OpenCV `fillPoly`, bit-exact, batched, CPU or GPU |
| [[eosgg.ops.resize]] | `resize_bilinear_u8`: OpenCV `INTER_LINEAR` on uint8, exact when shrinking |
| [[eosgg.models.relation]] | geometry encodings and layout masks, semantic filter, PPG, RPCM predictor, `RelationHead`, `SceneGraph` |
| [[eosgg.models.sgg]] | `SceneGraphGenerator` (detector features + relation head), RPCM checkpoint loading, eosgg save / load |
| [[eosgg.ops.obb]] (addition) | `poly2obb_min_area` takes any number of points |
| [[eosgg.models.detectors]] (addition) | `RotatedBBoxHead.shared` exposes the 4096-d embeddings |
| [[eosgg.models.convert]] (addition) | `convert_rpcm_predictor`, `convert_relation_head` |
| [[eosgg.cli]] (addition) | `eosgg sgg convert`, `eosgg sgg predict` |

## Results

| Check (date) | Reference | Result |
| --- | --- | --- |
| `fill_poly` (14:29 +0100) | OpenCV 4.11 `fillPoly`, 80,000 random boxes plus 30,008 polygons, partly off-canvas | **exact**, CPU and GPU |
| `resize_bilinear_u8` (14:42 +0100) | OpenCV `resize`, committed fixture and the real 3384→1024 case | **exact** when shrinking; 0.03–0.24 % of pixels off by 1 when enlarging |
| Geometry (14:36 +0100) | legacy feature extractor on real image 0701 | layout masks exact on all 20,000 masks; union boxes within 7e-6 relative, no 90° flips |
| Pairs (14:37 +0100) | legacy semantic filter + PPG, real data, CPU | **exact**, including the order of the 10,000 kept pairs |
| Predictor, tiny random weights (14:38 +0100) | legacy `RPCM`, committed fixture | features exact, graph within ~1e-7 relative, labels identical, probabilities within 6e-9 |
| Full head, tiny fixture (14:38 +0100) | legacy `ROIRelationHead` | identical pairs, ranking and labels |
| Real weights, image 0701, both tasks (14:44 +0100) | legacy run in `.venv-legacy`, fp32 | input image identical; same pair set; predicate and object labels agree 100 %; probabilities within 7.2e-6; top-100 triplet rank agreement 98 % (PredCls) / 100 % (SGCls), differences only on near ties |

- Image 0701 (3384×3208 → 1024×971, padded to 992): 129 objects, 16,512 pairs, 11,301 after
  the semantic filter, 10,000 after PPG.
- Speed: about 2.4–3.9 s per image on the RTX PRO 5000 (fp32). `eosgg sgg convert` takes
  about 16 s per checkpoint (5.0 GB → 2.0 GB); `eosgg sgg predict` on 0701 and 0717 (129 and
  566 objects) took 14 s in total, with sensible triplets such as `crane over dock`.
- Tests: 280 pass in CI conditions (4 local-only tests skip); the 2 real-weight RPCM tests
  pass locally in 33 s (14:51 +0100). ruff and mypy are clean.

## Commits

| Hash | Date | Message |
| --- | --- | --- |
| `9bb3305` | 2026-12-20 14:24 +0100 | feat: fit minimum-area rectangles around any number of points |
| `cab0968` | 2026-12-20 14:24 +0100 | refactor: expose the shared box head embeddings |
| `51613d4` | 2026-12-20 14:29 +0100 | test: dump relation head fixtures from the legacy env |
| `2cc1d7f` | 2026-12-20 14:29 +0100 | feat: rasterise polygons exactly like cv2.fillPoly in pure torch |
| `2cac7e2` | 2026-12-20 14:36 +0100 | feat: add relation head geometry encodings and layout masks |
| `a22176d` | 2026-12-20 14:37 +0100 | feat: add semantic pair filter and ppg pair pruning |
| `46c54de` | 2026-12-20 14:38 +0100 | feat: add rpcm relation predictor |
| `506a90e` | 2026-12-20 14:38 +0100 | feat: add relation head for predcls and sgcls |
| `0be726d` | 2026-12-20 14:42 +0100 | test: dump cv2 bilinear resize fixtures from the legacy env |
| `e323c27` | 2026-12-20 14:42 +0100 | feat: resize uint8 images exactly like cv2 bilinear in pure torch |
| `e9ce058` | 2026-12-20 14:44 +0100 | feat: add scene graph generator with rpcm checkpoint conversion |
| `ceddd6c` | 2026-12-20 14:50 +0100 | fix: copy the allowed class pairs in the semantic filter |
| `3c46293` | 2026-12-20 14:50 +0100 | feat: add sgg convert and predict commands |
| `01a3526` | 2026-12-20 14:51 +0100 | docs: document scene graph generation in the readme |

The vault commit that records this phase comes after them.

## Deviations and findings

- **OpenCV had to be emulated exactly, not approximated.** A `F.interpolate` resize differed
  by one grey level on some pixels and moved relation features by 0.7 %; a polygon fill with
  a different edge rule changes border pixels of the 27×27 masks. Both are now bit-exact
  ports of OpenCV's integer arithmetic ([[eosgg.ops.resize]], [[eosgg.ops.raster]]).
- **SGCls leaks ground truth in legacy.** The semantic filter and PPG read the ground-truth
  labels even in SGCls. In eosgg this is explicit: the Python API filters on predicted classes
  unless `filter_labels` is given, and the CLI passes the ground truth by default
  (`--gt-filter/--no-gt-filter`) to match the paper.
- **Allowed pairs are derived, not shipped.** The legacy `SF_list.json` equals the matrix
  built from the train split of the annotation cache (145 pairs), so eosgg derives it.
- **Sparse graph instead of dense adjacency.** RPCM's graph step builds dense
  objects × relations matrices; eosgg uses scatter-adds with the same result (tested against
  a dense reference), so 10,000 pairs fit easily on the GPU.
- **A legacy `+1` quirk is kept** in `pair_info` (HBB widths) so the trained weights see the
  features they were trained on.
- **Aliasing bug (14:50 +0100).** `Tensor.bool()` returns the same tensor when it is already
  boolean, so `SemanticPairFilter` shared its buffer with the caller's matrix; fixed with a
  copy (`ceddd6c`). Only a test that zeroed the buffer exposed it.

## Open points

- **SGDet** (`LOBB_RPCM_SGDet.pth`; predicted boxes from HOD-Net, whole-image path for the
  17 % of relations that cross 1024 px tiles) and the **HBB** checkpoints: Phase 4b.
  Update 2026-12-20 16:04 +0100: OBB SGDet is done in [[Phase 4b SGDet]]; HBB moves to Phase 4c.
- Other relation heads (Motifs, IMP, GPS-Net, SHA, HetSGG, PE-Net): later.
- **Evaluation** (R@K, mR@K, HMR) and training: Phase 5.
