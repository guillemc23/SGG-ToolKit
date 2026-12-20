---
type: module
title: "eosgg.models.relation"
status: developing
created: 2026-12-20T14:54+01:00
updated: 2026-12-20T14:54+01:00
tags:
  - engineering
  - module
  - relation
related:
  - "[[Phase 4 Relation]]"
  - "[[ADR-0009 Relation head port and legacy-exact preprocessing]]"
  - "[[RPCM]]"
  - "[[PPG Network]]"
  - "[[eosgg.models.sgg]]"
  - "[[eosgg.ops.raster]]"
  - "[[eosgg.models.detectors]]"
---

# `eosgg.models.relation`

**Package:** `src/eosgg/models/relation/` · **Added:** `2cac7e2` – `506a90e`
(2026-12-20 14:36–14:38 +0100) · **Tests:** `tests/models/test_relation_{geometry,pairs,rpcm,head}.py`
(fixture `tests/fixtures/relation_parity_v1.pt`, dumped by `51613d4`)

The relation stage of the STAR toolkit for OBB boxes: geometric encodings, the semantic
class-pair filter, [[PPG Network]] pair pruning and the [[RPCM]] predictor, joined by
`RelationHead` for **PredCls** and **SGCls**. Ported from
`legacy/maskrcnn_benchmark/modeling/roi_heads/relation_head/` (`relation_head.py`,
`sema_filter.py`, `PPG.py`, `roi_relation_feature_extractors.py`, `roi_relation_predictors.py`,
`utils_relation.py`).

Conventions: boxes are le90 `(cx, cy, w, h, angle)` in **input pixels** (after the 1024 px
rescale); labels are background-first (objects 1..48, predicates 1..58); `image_size` is the
padded input's `(width, height)`; pairs are `(P, 2)` int64 `(subject, object)` indices.

## `geometry`

| Function | Output | Legacy source |
| --- | --- | --- |
| `obb_info(boxes, image_size)` | `(N, 9)` OBB encoding relative to the image | `encode_orientedbox_info` |
| `box_info(boxes, image_size)` | `(N, 8)`: enclosing HBB and `(cx, cy, w, h)`, divided by `max(W, H, 100)` | `get_box_info_or` |
| `pair_info(head, tail)` | `(P, 32)` pair geometry; keeps the legacy `+1` widths, empty intersections zeroed | `get_box_pair_info_or` |
| `legacy_corners(boxes)` | `(N, 4, 2)` corners in the legacy order and arithmetic | `obb2poly_le90` |
| `union_boxes(head, tail)` | `(P, 5)` minimum-area rectangle around both boxes' 8 corners (float64 fit) | `boxlist_union(..., flag2=True)` (`cv2.minAreaRect`) |
| `layout_masks(head, tail, image_size, size=27)` | `(P, 2, 27, 27)` head / tail masks via [[eosgg.ops.raster]] | `RelationFeatureExtractor.encoder_box` (`cv2.fillPoly`) |

## `pairs`

| Name | Role |
| --- | --- |
| `candidate_pairs(n)` | all ordered pairs `i ≠ j`, legacy order |
| `allowed_class_pairs(images, num_classes, split="train")` | `(C + 1, C + 1)` bool matrix of (subject class, object class) seen in training; equals `SF_list.json` (145 pairs) |
| `SemanticPairFilter(allowed)` | keeps allowed pairs, order preserved; copies `allowed` into a buffer |
| `ppg_features(boxes, labels, pairs, num_classes)` | `(P, 2C + 7)`: two one-hot classes, rotated IoU, diagonal, distance and area ratios |
| `PairAutoencoder` | one PPG autoencoder, legacy layer layout |
| `PairProposalGenerator(num_classes, max_pairs=10000, chunk_pairs=262144)` | above `max_pairs`, keeps the pairs with the lowest mean reconstruction error of two chained autoencoders, best first |

## `rpcm`

- `RPCMConfig(num_classes=48, num_predicates=58, feature_dim=4096, hidden_dim=512,
  embed_dim=200, word_dim=300, mlp_dim=2048, gcn_steps=4)`; `feature_dim` must equal
  `2 · mlp_dim`.
- `PairwiseFeatureExtractor`: object, union, class-embedding and position features per pair.
- `GraphCollect`: one message step between objects and relations. The legacy code builds
  dense objects × relations matrices; eosgg scatter-adds over the pair indices (rel–rel
  messages by inclusion–exclusion), tested equal to a dense reference.
- `onehot_logits(labels, num_classes)`: PredCls object "logits" (1000 on the given class).
- `RPCMPredictor.forward(roi, union, boxes, image_size, pairs, labels=None, logits=None)` →
  `(object_logits (N, C + 1), predicate_logits (P, R + 1))`.

## `head`

- `RelationHeadConfig(task, rpcm, roi_channels=256, layout_size=27, max_pairs=10000,
  semantic_filter=True, union_chunk=4096)`; `.for_task(task)` sets 4 graph steps for
  PredCls and 3 for SGCls, as the checkpoints were trained.
- `RelationHead(config, allowed_pairs)`: `rect_conv` (layout-mask CNN), `semantic_filter`,
  `ppg`, `predictor`. `forward(features, roi_head, boxes, image_size, labels=None,
  filter_labels=None) -> SceneGraph`. Object and union features come from the detector's RoI
  head (`RotatedBBoxHead.shared`, 4096-d); a union feature is
  `shared(RoI-aligned union box + rect_conv(layout masks))`, computed in chunks of 4096 pairs. In SGCls
  the object logits come from the detector's classifier. With no pair left it returns an
  empty graph.
- `filter_labels`: classes the semantic filter and PPG read. Default: `labels` (PredCls) or
  the predicted classes (SGCls). The legacy SGCls evaluation passes the ground truth here
  ([[ADR-0009 Relation head port and legacy-exact preprocessing]]).
- `SceneGraph`: `boxes`, `labels`, `scores`, `object_logits`, `pairs`, `predicates`,
  `predicate_scores`, `triple_scores` (subject × object × predicate probability, decreasing;
  ties keep pair order).

## Parity

See [[Phase 4 Relation]]: layout masks, pairs, semantic filter and PPG are exact against the
legacy code on real data; with the published weights on image 0701 the labels agree 100 % and
probabilities within 7.2e-6.
