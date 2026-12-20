---
type: engineering
title: "Phase 3 Detector"
status: developing
created: 2026-12-20T03:20+01:00
updated: 2026-12-20T13:59+01:00
tags:
  - engineering
  - changelog
  - phase-3
related:
  - "[[Phase 2 Data]]"
  - "[[HOD-Net]]"
  - "[[ADR-0008 Detector port and checkpoint conversion]]"
  - "[[Reference oriented-det]]"
  - "[[Legacy Environment and MMCV Parity]]"
---

# Phase 3: oriented detector (HOD-Net) in plain PyTorch

**Branch:** `feat/phase-3-detector` (rebased onto `gui-dev` at `2e5b5fd`, after the CI merge) · **Started:**
2026-12-20 03:20 +0100 · **Implemented:** 2026-12-20 04:19 +0100 · **Checked end to end with
the CLI:** 2026-12-20 13:54 +0100 (not merged yet)

## Goal

Run the STAR toolkit's oriented detector, [[HOD-Net]], without mmcv / mmdet / mmrotate, load
its published weights, and reproduce its outputs. Decisions are in
[[ADR-0008 Detector port and checkpoint conversion]].

## What HOD-Net is (from the legacy code, 2026-12-20 03:25 +0100)

- `OBB_swin_L_OBD.pth`: 4.27 GB, mmdet 2.26, 534.3 M parameters in **two** Oriented R-CNNs
  (`backbone`, `neck`, `rpn_head`, `roi_head` and the same with `_d2`). The 48 class names
  in `meta["CLASSES"]` are already in the eosgg vocabulary order.
- Each branch (`legacy/configs/RSOBB/STAR_obb_sgdet.py`): Swin-L (embed 192, depths
  2-2-18-2, heads 6-12-24-48, window 7), FPN 256 with 5 levels, oriented RPN (3 anchors per
  location, midpoint-offset coder), rotated RoI align 7×7 on the first 4 levels with
  **`finest_scale=16`** (mmdet's default is 56), a shared-2FC head **4096** wide, a
  class-agnostic DeltaXYWHA coder with edge swap and projected centres.
- Test settings: RPN `nms_pre` 2000, HBB NMS 0.8, 2000 proposals; RoI score 0.05, rotated
  NMS 0.1, 2000 detections.
- `RotatedTwoStageDetector_Mul.simple_test` (in `two_stage_RS_multi_12.py`) tiles the image
  at 1024 px with a 200 px gap; images larger than a tile are halved into a pyramid; tiles are
  padded with a normalised value of about the mean colour; results are merged with a
  per-class rotated NMS at 0.4. See [[eosgg.models.detectors]] for the full algorithm.

## Modules (all delivered)

| Module | Contents |
| --- | --- |
| [[eosgg.models.backbones]] | `SwinBackbone` (torchvision tree, mmdet shifts, per-stage norms), `swin_large` |
| [[eosgg.models.necks]] | `FPN` (torchvision FPN + max-pool level) |
| [[eosgg.models.detectors]] | anchors, coders, `OrientedRPNHead`, `OrientedRoIHead`, `Detections`, `OrientedRCNN`, `HODNet` |
| [[eosgg.models.convert]] | mmdet / mmrotate → eosgg state dicts, checkpoint loading and saving, architecture inference |
| [[eosgg.cli]] (addition) | `eosgg detector convert`, `eosgg detector predict` |
| [[eosgg.ops.rotated]] (fixes) | robust IoU for near-duplicate and zero-area boxes |

## Results

Parity is checked at three levels ([[Legacy Environment and MMCV Parity]]):

| Check (date) | Reference | Result |
| --- | --- | --- |
| Tiny random-weight parts, committed fixture (03:32–03:45 +0100) | mmdet Swin + FPN, mmrotate RPN + RoI head and both coders, built from the legacy config | Swin and FPN within 1e-4; anchors exact; coders within 1e-4 (encode) / 1e-3 px (decode); proposals and detections identical in content and order |
| One branch, real weights, 512 px crop of test image 0717 (03:48 +0100) | mmrotate parts loaded from `OBB_swin_L_OBD.pth`, CPU | FPN features within 8e-6; all 2000 proposals in the same order; the 50 detections with the same labels, scores within 4e-6, boxes within 4e-5 px |
| Full HOD-Net, real weights, whole test image 0717, 3764×3448 (04:19 +0100) | the genuine legacy `simple_test`, CPU | **the same 856 detections**: scores within 1.5e-5, box IoU above 0.99998, class logits within 6e-4 |

- Speed: the whole-image run takes **18.5 s** on the RTX PRO 5000 (31 tiles, about 0.6 s
  each: Swin-L 0.4 s, RPN 0.05 s, RoI head 0.2 s, NMS 0.03 s), against 3 min 58 s for the
  legacy code on 16 CPU threads.
- **End to end with the CLI** (2026-12-20 13:50–13:54 +0100): `eosgg detector convert` turns
  the 4.27 GB mmrotate file (weights plus optimizer state) into a 2.14 GB eosgg checkpoint in
  24 s; `eosgg detector predict` on it gives the same 856 detections as legacy on 0717, scores
  within 1.5e-5. A first run gave 857: cuDNN's default TF32 convolutions move scores by about
  1e-3 and pushed a ship over the 0.05 threshold. TF32 is now opt-in (`--tf32`, 11 s instead
  of 18 s per image), see `880f1a5`.
- Tests: 231 pass in CI conditions (2 local-only tests skip), 233 with the weights. ruff
  (`D` + `ANN`) and mypy are clean.

## Commits

| Hash | Date | Message |
| --- | --- | --- |
| `b9f0deb` | 2026-12-20 03:32 +0100 | test: dump oriented r-cnn component fixtures from the legacy env |
| `67e48e3` | 2026-12-20 03:35 +0100 | feat: add swin backbone with mmdet weight conversion |
| `52b7312` | 2026-12-20 03:37 +0100 | feat: add fpn neck with mmdet weight conversion |
| `a5d554d` | 2026-12-20 03:42 +0100 | fix: make rotated iou robust to near-duplicate boxes |
| `26b2484` | 2026-12-20 03:42 +0100 | feat: add anchor generator and oriented r-cnn box coders |
| `aeebcbb` | 2026-12-20 03:43 +0100 | feat: add oriented rpn head inference |
| `374929c` | 2026-12-20 03:45 +0100 | feat: add oriented roi head inference |
| `87266e5` | 2026-12-20 03:48 +0100 | feat: add oriented r-cnn detector and hod-net checkpoint loading |
| `2eb6720` | 2026-12-20 03:52 +0100 | feat: add hod-net multi-scale inference for large images |
| `08b558b` | 2026-12-20 04:19 +0100 | fix: cap rotated intersections at the smaller box in nms too |
| `f8fccfd` | 2026-12-20 04:19 +0100 | feat: add hod-net checkpoint conversion and detector cli |
| `17f842b` | 2026-12-20 04:19 +0100 | test: compare hod-net pyramid inference with the legacy toolkit |
| `880f1a5` | 2026-12-20 13:54 +0100 | tweak: run detector predict without tf32 unless asked |
| `e9335b3` | 2026-12-20 13:57 +0100 | docs: record phase 3 detector port, parity results and adr-0008 in vault |
| `6b63937` | 2026-12-20 13:57 +0100 | docs: document hod-net detection in the readme |

The commit that adds the last two rows comes after them. The last three
04:19 commits were first made with the fix folded into the CLI commit (the pre-commit mypy
hook had rejected the fix commit); they were split again before pushing. At 13:57 the branch
was rebased onto `gui-dev` after the CI merge (PR #3), so every hash above is the rebased one.

## Deviations and findings

- **Rotated IoU bugs found by the port** ([[eosgg.ops.rotated]]). Two float32 near-duplicate
  boxes got an IoU of 0.33 (mmcv 1.6: 0.67; 213 of 3000 near-duplicate pairs below 0.999 in
  mmcv). Fixed with clipping tolerances relative to the box size (03:42). Those tolerances
  then gave zero-height boxes a phantom intersection inside NMS, which suppressed one legacy
  detection on image 0717; the cap at the smaller box area now applies everywhere (04:19).
- **Swin shift on small maps.** torchvision skips the window shift when a map fits in one
  window; mmdet does not. eosgg follows mmdet, so the outputs match for any input size.
- **Legacy quirk kept: ship-only refinement.** Half-resolution tiles are refined at full
  resolution only when they contain a *ship* detection (the legacy code reads the class-0
  result list). Kept as `HODNetConfig.refine_classes=(1,)`, can be set to `None`.
- **Legacy quirk kept: refinement needs an exact half scale.** Refinement only runs when the
  image width is even (`width / (width >> 1) == 2`).
- **Degenerate detections.** The midpoint-offset coder can produce zero-height boxes (corner
  ties within 0.1 px near axis-aligned angles; mmrotate does the same). Image 0717 yields two.
  They are kept, as in legacy; evaluation will have to treat them as never matching.
- **The legacy image pipeline was not ported here.** The comparison feeds both detectors the
  same normalised image; whether the SGDet pipeline padded or resized images before
  `simple_test` is checked with the relation models in Phase 4.

## Open points

- **Training path**: anchor and RoI target assignment (rotated IoU), samplers, losses
  (encoded-space Smooth L1), the training augmentations (`PolyRandomRotate` with
  `filter_border`, flips, resize) and the optimiser groups. This belongs with the engine
  phase; the oriented-det findings for it are listed in [[Reference oriented-det]].
- `proposal_index` of merged HOD-Net detections refers to the proposals of the tile each
  detection came from; a tile id may be needed if Phase 4 reads proposal features.
- `batched_nms_rotated` greedy loop runs on the CPU; fine at 0.03 s per tile, revisit if
  training needs it.
