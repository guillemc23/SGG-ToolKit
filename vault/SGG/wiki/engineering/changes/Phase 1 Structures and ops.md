---
type: engineering
title: "Phase 1 Structures and ops"
status: evergreen
created: 2026-12-20T02:02+01:00
updated: 2026-12-20T02:45+01:00
tags:
  - engineering
  - changelog
  - phase-1
related:
  - "[[Package Architecture]]"
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[Phase 0 Rules and restructure]]"
  - "[[Legacy Environment and MMCV Parity]]"
  - "[[Reference oriented-det]]"
---

# Phase 1: box structures and pure-PyTorch ops

**Branch:** `feat/phase-1-structures-ops` (from `gui-dev` at `1595f0e`) · **Started:**
2026-12-20 02:02 +0100 · **Implemented:** 2026-12-20 02:11 +0100 (not merged yet)

## Goal

Replace every `mmcv.ops` / `mmrotate.core` geometry primitive and the `maskrcnn_benchmark`
`BoxList` with typed, tested, pure-PyTorch code. This is the foundation for the data pipeline
(Phase 2), the detector (Phase 3) and the relation heads (Phase 4).

## Modules (all delivered)

| Module                        | Replaces (legacy)                                                                             | Contents                                                                                       |
| ----------------------------- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `eosgg.ops.obb`               | `structures/boxlist_ops.py` (`norm_angle`, `obb2poly_le90`, `poly2obb_le90`), `mmrotate.core` | le90 angle normalisation, OBB regularisation, OBB ↔ polygon, OBB → enclosing HBB, HBB → OBB    |
| `eosgg.ops.hbb`               | `mmdet.core.bbox.iou_calculators.bbox_overlaps`, `layers/nms.py`                              | HBB IoU / IoF (pairwise and aligned), re-exported torchvision NMS                              |
| `eosgg.ops.rotated`           | `mmcv.ops.box_iou_rotated`, `mmcv.ops.nms_rotated`                                            | Rotated IoU / IoF by convex polygon clipping, rotated NMS and batched NMS                      |
| `eosgg.ops.roi_align_rotated` | `mmcv.ops.RoIAlignRotated`                                                                    | Rotated RoI align with bilinear sampling (mmcv/detectron2 semantics), function and `nn.Module` |
| `eosgg.structures.box_list`   | `structures/bounding_box.py`, `boxlist_ops.py`                                                | `BoxList` (`xyxy`, `xywh`, `xywha`), resize, flip, clip, area, fields, concat, IoU, NMS        |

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

**Update 2026-12-20 02:45 +0100:** the legacy environment was recreated (Python 3.10, torch 1.12.1, mmcv-full
1.6.0) and every op now also has a parity test against real MMCV / mmrotate outputs. See
[[Legacy Environment and MMCV Parity]]. Lessons from DL4EO's MMRotate-free framework are mapped
to phases in [[Reference oriented-det]].

## Module notes

- [[eosgg.ops.obb]]: le90 conversions
- [[eosgg.ops.hbb]]: HBB IoU / IoF and torchvision re-exports
- [[eosgg.ops.rotated]]: rotated IoU / IoF, NMS and batched NMS
- [[eosgg.ops.roi_align_rotated]]: rotated RoI align
- [[eosgg.structures.box_list]]: `BoxList`

Decision recorded: [[ADR-0006 Box coordinate and angle conventions]].

## Results

- The test suite went from 29 to 98 tests, all passing. ruff (`D` + `ANN`) and mypy are clean.
- Rotated IoU matches exact shapely intersections to within 1e-9. float32 at 30k px is within
  1.9e-7 of float64.
- Rotated RoI align at angle 0 equals torchvision `roi_align`.
- CPU timings: 3000×3000 rotated IoU 0.60 s, rotated NMS 0.42 s, rotated RoI align for 1,024
  RoIs (C=256, 7×7) 0.46 s.
- **MMCV 1.6.0 parity (2026-12-20 02:45 +0100)**: rotated IoU within 1.8e-7, NMS keep lists identical, RoI align
  within 6.1e-6 (forward) and 4.8e-6 (gradient), le90 transforms within 1e-13, flips exact.
- **GPU (2026-12-20 02:45 +0100)**: CUDA matches CPU. On an RTX PRO 5000 Blackwell, IoU 3000×3000 takes 5 ms, NMS
  6 ms, RoI align (1,024 RoIs) 18 ms.
- The suite has 124 tests (23 parity, 3 CUDA), all passing.

## Commits

| Hash | Date | Message |
| --- | --- | --- |
| `6d98d95` | 2026-12-20 02:02 +0100 | docs: add phase 1 plan to vault |
| `e0563ac` | 2026-12-20 02:03 +0100 | dev: use importlib import mode for pytest |
| `15c172e` | 2026-12-20 02:03 +0100 | feat: add le90 obb conversion utilities |
| `d44eb26` | 2026-12-20 02:04 +0100 | dev: treat torchvision as untyped in mypy |
| `425cf29` | 2026-12-20 02:04 +0100 | feat: add hbb iou with iou and iof modes |
| `f3567aa` | 2026-12-20 02:07 +0100 | feat: add pure-pytorch rotated box iou and nms |
| `b450254` | 2026-12-20 02:09 +0100 | feat: add pure-pytorch rotated roi align |
| `66387b2` | 2026-12-20 02:11 +0100 | feat: add boxlist structure for hbb and obb boxes |

| `0b46ea7` | 2026-12-20 02:13 +0100 | docs: record phase 1 modules, adr-0006 and results in vault |
| `613abce` | 2026-12-20 02:34 +0100 | chore: use cuda 13.2 torch wheels on python 3.13 (user's pyproject change) |
| `a6c683e` | 2026-12-20 02:34 +0100 | dev: target python 3.13 in ruff and mypy |
| `a3f2579` | 2026-12-20 02:45 +0100 | chore: ignore legacy venvs and track test fixtures |
| `b0e7493` | 2026-12-20 02:45 +0100 | docs: allow mmcv only in scripts/legacy for parity fixtures |
| `bfc0f66` | 2026-12-20 02:45 +0100 | dev: treat mmcv and cv2 as untyped in mypy |
| `4b0488a` | 2026-12-20 02:45 +0100 | dev: add script to recreate the legacy mmcv environment |
| `52170f8` | 2026-12-20 02:45 +0100 | dev: add typer cli to dump mmcv parity fixtures |
| `d6c3aff` | 2026-12-20 02:45 +0100 | test: add parity tests against mmcv 1.6.0 outputs |
| `ffec6d6` | 2026-12-20 02:45 +0100 | test: check rotated ops give the same results on cuda |

The vault commit that records this table comes after the last hash above.

## Deviations and findings

- The first float32 precision check failed (1.3e-4 error). Building corners in each pair's local
  frame, rather than subtracting an origin from absolute corners, brought the error down to
  1.9e-7.
- For unaligned RoIs smaller than one feature pixel, mmcv's rotated kernel and torchvision's HBB
  `roi_align` disagree (centre-based vs top-left growth). eosgg follows mmcv and has a dedicated
  test for it.
- Two tooling commits were needed: pytest `--import-mode=importlib` for the mirrored test
  folders, and mypy overrides for untyped torchvision and shapely.
- `shapely` was added as a **dev-only** dependency, for reference tests.
- The legacy `BoxList.crop` and non-tensor fields were not ported (see
  [[eosgg.structures.box_list]]).

## Still open

- ~~Parity against MMCV outputs~~: done 2026-12-20 02:45 +0100.
- ~~GPU performance~~: measured 2026-12-20 02:45 +0100; fast enough that no `perf:` work is planned.
- `poly2obb` (longest edge) vs cv2 `minAreaRect` for STAR annotations: decide in Phase 2.
- MMCV's `nms_rotated(labels=...)` ignores labels; anything in `legacy/` that relied on it was
  class-agnostic. Check the relation-head call sites when porting them in Phase 4.

## Log

- 2026-12-20 02:02 +0100: phase started; plan recorded.
- 2026-12-20 02:11 +0100: all five modules implemented and tested; vault notes written.
- 2026-12-20 02:34 +0100: switched to Python 3.13 and torch 2.16 + cu132 (user's GPU setup).
- 2026-12-20 02:45 +0100: legacy MMCV environment recreated; MMCV parity and CUDA tests added; oriented-det
  lessons recorded. PR into `gui-dev` opened for review.
