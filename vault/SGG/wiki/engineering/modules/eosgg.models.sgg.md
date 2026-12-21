---
type: module
title: "eosgg.models.sgg"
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

## File format `eosgg-sgg-v1`

`torch.save` of a dict: `format`, `classes`, `predicates`, `image_scale`, `relation_config`
(the `RelationHeadConfig` as a dict), `detector` (state dict of branch 0) and `relation`
(state dict, allowed class pairs included). About 2.0 GB, against 5.0 GB for the published
checkpoint (see [[ADR-0009 Relation head port and legacy-exact preprocessing]]).
