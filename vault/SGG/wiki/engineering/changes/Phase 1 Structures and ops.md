---
type: engineering
title: "Phase 1 Structures and ops"
status: developing
created: 2026-12-20T02:02+01:00
updated: 2026-12-20T02:02+01:00
tags:
  - engineering
  - changelog
  - phase-1
related:
  - "[[Package Architecture]]"
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[Phase 0 Rules and restructure]]"
---

# Phase 1: box structures and pure-PyTorch ops

**Branch:** `feat/phase-1-structures-ops` (from `gui-dev` at `1595f0e`) · **Started:**
2026-12-20 02:02 +0100

## Goal

Replace every `mmcv.ops` / `mmrotate.core` geometry primitive and the `maskrcnn_benchmark`
`BoxList` with typed, tested, pure-PyTorch code. This is the foundation for the data pipeline
(Phase 2), the detector (Phase 3) and the relation heads (Phase 4).

## Planned modules

| Module | Replaces (legacy) | Contents |
| --- | --- | --- |
| `eosgg.ops.obb` | `structures/boxlist_ops.py` (`norm_angle`, `obb2poly_le90`, `poly2obb_le90`), `mmrotate.core` | le90 angle normalisation, OBB regularisation, OBB ↔ polygon, OBB → enclosing HBB, HBB → OBB |
| `eosgg.ops.hbb` | `mmdet.core.bbox.iou_calculators.bbox_overlaps`, `layers/nms.py` | HBB IoU / IoF (pairwise and aligned), re-exported torchvision NMS |
| `eosgg.ops.rotated` | `mmcv.ops.box_iou_rotated`, `mmcv.ops.nms_rotated` | Rotated IoU / IoF by convex polygon clipping, rotated NMS and batched NMS |
| `eosgg.ops.roi_align_rotated` | `mmcv.ops.RoIAlignRotated` | Rotated RoI align with bilinear sampling (mmcv/detectron2 semantics), function and `nn.Module` |
| `eosgg.structures.box_list` | `structures/bounding_box.py`, `boxlist_ops.py` | `BoxList` (`xyxy`, `xywh`, `xywha`), resize, flip, clip, area, fields, concat, IoU, NMS |

## Conventions fixed in this phase

- **Coordinates are continuous**: a box's width is `x2 - x1`, as in torchvision and mmdet 2.x.
  The legacy `maskrcnn_benchmark` code used `TO_REMOVE = 1`; this project does not.
- **OBB format** is `(cx, cy, w, h, angle)`, with the angle in radians and the **le90**
  convention: angle in `[-π/2, π/2)` and `w ≥ h`, with `w` along the angle direction. This is
  the same as `version='le90'` in the legacy configs.
- **Rotation sense**: corner = centre + R(angle) · (±w/2, ±h/2) in image coordinates (y down),
  which is the same as mmrotate `obb2poly_le90` and mmcv `RoIAlignRotated(clockwise=True)`.

## Verification strategy

The legacy MMCV environment is not installed, so the references are independent instead:

- rotated IoU is checked against exact polygon intersection with `shapely` (dev-only
  dependency)
- rotated RoI align at angle 0 is checked against `torchvision.ops.roi_align(aligned=True)`
- conversions are checked for round trips, and `gradcheck` covers the differentiable ops

Parity against MMCV outputs can be added later as fixtures if the legacy environment is
recreated.

## Log

- 2026-12-20 02:02 +0100: phase started; plan recorded.
