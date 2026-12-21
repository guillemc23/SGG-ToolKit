---
type: module
title: "eosgg.evaluation"
status: developing
created: 2026-12-21T02:23+01:00
updated: 2026-12-21T02:23+01:00
tags:
  - engineering
  - module
  - evaluation
related:
  - "[[Phase 5 Evaluation]]"
  - "[[ADR-0012 Evaluation scope and legacy metric definitions]]"
  - "[[STAR Evaluation Metrics]]"
  - "[[eosgg.ops.rotated]]"
  - "[[eosgg.ops.hbb]]"
  - "[[eosgg.cli]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# `eosgg.evaluation`

**Files:** `src/eosgg/evaluation/sgg.py` (`2c0d560`, 2026-12-21 01:50 +0100),
`src/eosgg/evaluation/detection.py` (`2cbc3a5`, 2026-12-21 01:58 +0100) · **Tests:**
`tests/evaluation/test_sgg.py`, `tests/evaluation/test_sgg_parity.py`,
`tests/evaluation/test_detection.py`

The STAR benchmark metrics ([[STAR Evaluation Metrics]]): MR@K, mMR@K and HMR@K for scene
graphs, and per-class AP and mAP for detection. Both take plain tensors (boxes, labels,
pairs, predicates, scores), so they do not depend on the models: anything that ranks
relations can be scored. Box formats follow [[ADR-0006 Box coordinate and angle conventions]]:
`(N, 5)` le90 `(cx, cy, w, h, angle)` or `(N, 4)` `(x1, y1, x2, y2)`, dispatched on the last
dimension; ground truth and predictions must share the format and the pixel frame.

## Scene graph metrics (`eosgg.evaluation.sgg`)

| Name | Role |
| --- | --- |
| `match_relations(gt_boxes, gt_labels, gt_relations, boxes, labels, pairs, predicates, iou_threshold=0.5, top=None, pixel_offset=0.0)` | `(G,)` rank of the first prediction recalling each ground-truth relation, `-1` if none |
| `ImageMatches(ranks, predicates, num_pairs)` | one image's result; `recall(k)`, `predicate_recall(k, P)` |
| `SceneGraphEvaluator(num_predicates, ks=(1000, 1500, 2000), iou_threshold=0.5, pixel_offset=0.0)` | `update(...)` per image, `compute()` |
| `SceneGraphMetrics` | `recall` (MR), `mean_recall` (mMR), `harmonic_recall` (HMR), `predicate_recall`, `num_images`, `num_skipped`; `summary()` |
| `harmonic_mean(a, b)` | HMR from MR and mMR |

**How it works.** The legacy `_compute_pred_matches` keeps, for each prediction, the list of
ground-truth relations it matches, and takes the union of the first K lists. Here each
ground-truth relation keeps only the rank of the first prediction that matches it: relation
`g` is recalled at K exactly when `0 <= rank[g] < K`, so one matching pass serves every K.
Matching is vectorised: a `(G, R)` triplet-label comparison (subject class, predicate,
object class), then subject and object IoU only for the label-equal candidates (aligned
`box_iou_rotated` / `box_iou`), then a `scatter_reduce(amin)` for the first rank. Only the
`max(K)` best pairs are matched.

**Definitions kept from the legacy code** (see
[[ADR-0012 Evaluation scope and legacy metric definitions]]):

- Graph constraint: each pair keeps its best predicate, pairs ranked by triple score (the
  order of `SceneGraph`).
- Per image, MR = recalled ground-truth relations / distinct ground-truth pairs. A pair
  recalled with two predicates (two detections overlapping one object) counts twice.
- mMR: per predicate, the mean of its per-image recall over the images where it occurs; then
  the mean over **all** predicates, a predicate that never occurs counting 0 (all 58 occur in
  the STAR test split, checked 2026-12-21 01:43 +0100).
- Images without ground-truth relations or without predicted pairs are left out of every
  average (`num_skipped`).
- IoU ≥ 0.5 for both boxes. Horizontal boxes use continuous widths by default;
  `pixel_offset=1` reproduces the legacy `x2 - x1 + 1` (`boxlist_iou`). PredCls and SGCls use
  the ground-truth boxes, so only SGDet can change.

## Detection metrics (`eosgg.evaluation.detection`)

| Name | Role |
| --- | --- |
| `match_detections(boxes, scores, gt_boxes, iou_threshold=0.5, pixel_offset=0.0)` | true-positive flags of one image and class |
| `average_precision(recalls, precisions, mode="11points")` | VOC 2007 11-point or area AP |
| `DetectionEvaluator(num_classes, iou_threshold=0.5, mode="11points", pixel_offset=0.0)` | `update(boxes, labels, scores, gt_boxes, gt_labels)`, `compute()` |
| `DetectionMetrics` | `mean_ap`, per-class `ap`, `recall`, `num_gts`, `num_dets`; `summary(classes)` |

The matching is mmrotate's `tpfp_default` (mmdet's for horizontal boxes): a detection takes
its best-overlapping ground truth if the IoU reaches the threshold and no higher-scoring
detection took it; otherwise it is a false positive, with no fallback to the second-best
ground truth. Vectorised: each ground truth goes to the earliest (by score) candidate whose
best match it is. The mAP averages the classes that have ground truth (a class with ground
truth but no detection counts 0). Ties keep their input order (stable sort); the legacy sort
was unstable.

## Legacy source

| eosgg | legacy |
| --- | --- |
| `SceneGraphEvaluator`, `match_relations` | `maskrcnn_benchmark/data/datasets/evaluation/vg/sgg_eval.py` (`SGRecall`, `SGMeanRecall`, `_compute_pred_matches`, `_triplet`), `vg_eval.py` (`evaluate_relation_of_one_image`, `do_vg_evaluation`) |
| `DetectionEvaluator` | `mmrote_RS/mmrotate/core/evaluation/eval_map.py` (`eval_rbbox_map`, `tpfp_default`), `mmdetection_RS/mmdet/core/evaluation/mean_ap.py` (`eval_map`, `average_precision`) |

Not ported: the no-graph-constraint recall, zero-shot recall and pair accuracy (the legacy
evaluation registers them but never fills them, or has them commented out), and the
`phrdet` / `preddet` modes.

## Parity

| Check | Result |
| --- | --- |
| MR@K and mMR@K vs the legacy `evaluate_relation_of_one_image` + `SGRecall` + `SGMeanRecall` (`tests/fixtures/sgg_eval_parity_v1.pt`: PredCls, SGCls, SGDet × OBB, HBB; K = 5, 20, 100, 1000) | per-image recall identical, MR, per-predicate recall and mMR within 1e-12 |
| mAP vs `eval_rbbox_map` (OBB) and `eval_map` (HBB, with and without legacy coordinates), 11-point and area (`tests/fixtures/map_parity_v1.pt`) | per-class AP and mAP within 1e-6 (the legacy APs are float32) |
| Hand-made cases (ranks, class and box checks, rotated IoU, pixel offset, MR counting a pair twice, skipped images, absent predicates, HMR of the paper's numbers) | pass |

The mAP fixture first failed on two oriented classes: MMCV 1.6's `box_iou_rotated` is wrong
for two boxes of **exactly** the same width, height and angle (collinear edges), e.g. 0.31
for a true 0.90. On 2,000 random pairs it was off for 51 same-shape pairs (45 crossing 0.5),
and for none once the sizes differ by up to 3 % or the angles by up to 0.02 rad, so real
detections are not affected. The dump script now perturbs the size of the shifted boxes, and
`tests/ops/test_rotated.py` checks eosgg's exact `(1 - s) / (1 + s)` on such pairs.
