---
type: decision
title: "ADR-0011 Horizontal-box port and legacy quirks"
status: accepted
created: 2026-12-20T18:59+01:00
updated: 2026-12-20T18:59+01:00
tags:
  - engineering
  - decision
  - adr
  - hbb
related:
  - "[[Phase 4c HBB]]"
  - "[[ADR-0010 SGDet port and legacy tie behaviour]]"
  - "[[ADR-0009 Relation head port and legacy-exact preprocessing]]"
  - "[[ADR-0008 Detector port and checkpoint conversion]]"
  - "[[ADR-0007 STAR annotation source and split]]"
  - "[[eosgg.models.detectors]]"
  - "[[eosgg.models.relation]]"
  - "[[eosgg.models.sgg]]"
---

# ADR-0011: Horizontal-box port and legacy quirks

**Decided:** 2026-12-20 18:59 +0100 (applied from 2026-12-20 17:52 +0100 in the Phase 4c commits)

## Context

The STAR toolkit publishes a second family of checkpoints for horizontal boxes (HBB):
`HBB_swin_L_OBD.pth` (HOD-Net with Faster R-CNN branches) and `LHBB_RPCM_{PredCls,SGCls,
SGDet}.pth`. Their code path differs from the oriented one in many small ways, most of them
undocumented:

- The detector runs on `legacy/lib_mmdet`, the mmdet fork the toolkit installs as `mmdet`,
  not on upstream mmdet 2.x: its `StandardRoIHead` and `multiclass_nms` also return each
  detection's logits and per-class boxes. `TwoStageDetector_RS_HBB.simple_test` tiles
  differently from the oriented HOD-Net (power-of-two scales, four tiles per batch, the
  refinement trigger read from the last tile of a batch only).
- The relation head uses `PPG_HBB`, `encode_box_info` (9-d) and `get_box_info` with the old
  `+1` pixel widths, axis-aligned union masks built inline in the feature extractor, and a
  class NMS (`nms_overlaps`) over the full `N × N × C` IoU of the per-class boxes.
- The HBB scripts change the settings: 4 GCN steps in SGCls too (the oriented SGCls uses 3),
  and SGDet keeps PPG (oriented SGDet scores every pair).
- HBB SGDet (`batch`) drops zero-area detections, tries a last score threshold of `1e-6`
  (oriented: `1e-5`), and **feeds PPG labels matched to the ground truth** (IoU ≥ 0.5,
  otherwise label 0, which PPG's `eye(48)[label − 1]` one-hot maps to the last class).
- The legacy ground-truth HBB boxes come from the h5 `boxes_2000` field, stored at a 1/3
  scale and multiplied by 3 (up to a few pixels off).
- The `LHBB_RPCM_*.pth` files hold no `PPG_HBB.*` keys: the legacy head loads
  `relation_head/best_model_HBB.pth` when it is built, which equals the checkpoints'
  `CF_HBB.*` weights.

## Decision

1. **lib_mmdet is the reference** for the HBB detector, and its extra outputs are ported:
   `Detections.boxes_per_class` `(N, C + 1, 4)`, with the legacy column layout (column 0 a
   copy of class 1).
2. **One code path per module, switched by the box tensor's last dimension** (4 or 5), not
   by a separate set of HBB classes. `RelationHeadConfig.box_type` and
   `TwoStageDetector.box_type` record it; mismatches raise. `HODNet` picks `HBB_HODNET`
   automatically for horizontal branches.
3. **Reproduce the legacy numerics**, because the published weights were trained with them:
   the `+1` widths, the full-overlap class NMS, the zero-area drop, the `1e-6` threshold, the
   label-0 one-hot, 4 GCN steps in HBB SGCls, PPG in HBB SGDet, the per-axis float32 resize
   with floor/ceil mask rounding, and box clipping on resize (mmdet `Resize`).
4. **Ground-truth-matched SGDet labels are opt-in in Python, default in the CLI.**
   `SceneGraphGenerator.forward(image)` is strict (PPG reads predicted labels);
   `forward(image, boxes, labels)` reproduces the legacy matching. `eosgg sgg predict`
   passes the ground truth by default (`--gt-filter`) so that numbers stay comparable with
   the paper; `--no-gt-filter` gives the strict run. This mirrors the SGCls decision in
   [[ADR-0009 Relation head port and legacy-exact preprocessing]].
5. **Ground-truth HBB boxes are the envelopes of the annotated polygons** from the JSON
   cache ([[ADR-0007 STAR annotation source and split]]), not the coarse h5 boxes. The
   parity fixtures feed the same envelopes to both sides.
6. **Weights:** `convert_relation_head(..., box_type="hbb")` reads `CF_HBB.*`.

## Consequences

- The published HBB checkpoints run in plain PyTorch and reproduce the legacy outputs (see
  [[Phase 4c HBB]] for the measured margins).
- HBB evaluation numbers from eosgg will differ slightly from the paper's where the h5
  boxes and the polygon envelopes differ; test-split comparability otherwise holds.
- HBB SGDet in the CLI reads annotations by default, unlike oriented SGDet. A strict SGDet
  benchmark must pass `--no-gt-filter`.
- The `+1` quirks are confined to the relation head's feature functions; the detector and
  the box ops keep continuous coordinates
  ([[ADR-0006 Box coordinate and angle conventions]]).
