---
type: module
title: "eosgg.models.sgg"
status: developing
created: 2026-12-20T14:54+01:00
updated: 2026-12-20T18:59+01:00
tags:
  - engineering
  - module
  - relation
related:
  - "[[Phase 4c HBB]]"
  - "[[Phase 4b SGDet]]"
  - "[[Phase 4 Relation]]"
  - "[[ADR-0009 Relation head port and legacy-exact preprocessing]]"
  - "[[eosgg.models.relation]]"
  - "[[eosgg.models.detectors]]"
  - "[[eosgg.ops.resize]]"
  - "[[eosgg.cli]]"
---

# `eosgg.models.sgg`

**File:** `src/eosgg/models/sgg.py` · **Added:** `e9ce058` (2026-12-20 14:44 +0100) · **Tests:**
`tests/models/test_sgg.py` (tiny random model), `tests/models/test_sgg_checkpoint.py`
(local only: `EOSGG_RPCM_WEIGHTS`, `EOSGG_STAR_ROOT` and the `data/processed` parity dumps)

Whole-image scene graph generation from given boxes: one HOD-Net branch (the legacy
`RotatedTwoStageDetector_Mul` branch 0, see [[eosgg.models.detectors]]) supplies the feature
pyramid and RoI head, and a `RelationHead` ([[eosgg.models.relation]]) predicts the graph.

## Public API

| Name | Role |
| --- | --- |
| `rescale(image, boxes, scale=1024)` | mmcv `imrescale` + mmrotate `RResize`: long side to 1024 with [[eosgg.ops.resize]]; centres scale per axis, sides by `sqrt(w_scale · h_scale)` (float32) |
| `SceneGraphGenerator(detector, relation, image_scale=1024)` | `.task`, `prepare`, `predict_input`, `forward(image, boxes, labels=None, filter_labels=None) -> SceneGraph`; boxes in and out are in **original image pixels** |
| `load_rpcm_checkpoint(path, task, allowed_pairs, class_names)` | builds the model from a published `LOBB_RPCM_*.pth` |
| `save_sgg(model, path, class_names, predicate_names)` | writes the eosgg format `eosgg-sgg-v1` |
| `load_sgg(path)` | → `(model, classes, predicates)` |

`forward` takes a `(3, H, W)` RGB image with values in `[0, 255]` (any dtype), rescales it and
the boxes, normalises and pads like the detector, runs the relation head and returns the
graph with the caller's boxes.

## SGDet (Phase 4b, 2026-12-20 15:18 +0100, `7977b41`)

- `SceneGraphGenerator(detector, relation, image_scale=1024, coarse=None, size_divisor=32)`:
  `coarse` is the second HOD-Net branch (`_d2`); SGDet needs both.
- `detect(image) -> Detections`: the whole HOD-Net ([[eosgg.models.detectors]]) on the
  full-resolution image padded to `size_divisor`, then `select_detections`
  ([[eosgg.models.relation]]). Raises `ValueError` without `coarse`.
- `forward(image)` in SGDet: detect, rescale the detections to the 1024 px input, run the
  relation head with the detector logits; `graph.boxes` are the detections in image pixels
  (legacy reports them at the network scale). PredCls / SGCls without boxes raise
  `ValueError`.
- `load_rpcm_checkpoint(..., "sgdet", ...)` also converts the `_d2` branch.

## File format `eosgg-sgg-v1`

`torch.save` of a dict: `format`, `classes`, `predicates`, `image_scale`, `relation_config`
(the `RelationHeadConfig` as a dict), `detector` (state dict of branch 0) and `relation`
(state dict, allowed class pairs included). About 2.0 GB, against 5.0 GB for the published
checkpoint (see [[ADR-0009 Relation head port and legacy-exact preprocessing]]). SGDet files
also hold `coarse` (the second branch) and `size_divisor`: 3.1 GB. The size difference is
explained in [[ADR-0010 SGDet port and legacy tie behaviour]] (optimizer state and unused
modules).

## Horizontal boxes (Phase 4c, 2026-12-20 18:37 +0100, `365d3dd`)

- `SceneGraphGenerator(detector: TwoStageDetector, relation, ...)` takes either detector and
  exposes `box_type`; mixing a horizontal detector with an oriented relation head raises.
- `rescale(image, boxes, scale=1024, clip=True)`: horizontal boxes scale per axis and are
  clipped to the resized image (mmdet `Resize` with `bbox_clip_border`); `prepare(..., clip)`.
- `forward` checks the box width. In SGDet it accepts optional ground truth: horizontal
  models match the detections to it (IoU 0.5) and give PPG those labels, as the LHBB SGDet
  script does; without it PPG reads the predicted labels.
- SGDet (horizontal): HOD-Net with `HBB_HODNET`, selection with the HBB thresholds, class NMS
  on `boxes_per_class`; each reported box is the detection's box for its final class, in
  image pixels.
- `load_rpcm_checkpoint` and `load_sgg` build the detector with `build_detector` and store
  the box type in the relation config.
