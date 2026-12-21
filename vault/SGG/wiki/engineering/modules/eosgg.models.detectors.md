---
type: module
title: "eosgg.models.detectors"
status: stable
created: 2026-12-20T13:55+01:00
updated: 2026-12-21T21:23+01:00
tags:
  - engineering
  - module
  - models
  - detector
  - obb
related:
  - "[[Phase 5 Evaluation]]"
  - "[[ADR-0011 Horizontal-box port and legacy quirks]]"
  - "[[Phase 4c HBB]]"
  - "[[Phase 4b SGDet]]"
  - "[[eosgg.models.relation]]"
  - "[[Phase 4 Relation]]"
  - "[[Phase 3 Detector]]"
  - "[[ADR-0008 Detector port and checkpoint conversion]]"
  - "[[HOD-Net]]"
  - "[[eosgg.models.backbones]]"
  - "[[eosgg.models.necks]]"
  - "[[eosgg.models.convert]]"
  - "[[eosgg.ops.rotated]]"
  - "[[eosgg.ops.roi_align_rotated]]"
---

# `eosgg.models.detectors`

**Files:** `src/eosgg/models/detectors/{anchors,coders,rpn,roi_head,oriented_rcnn,hodnet}.py` ·
**Added:** 2026-12-20 03:42–03:52 +0100 (`26b2484`, `aeebcbb`, `374929c`, `87266e5`,
`2eb6720`) · **Tests:** `tests/models/test_{anchors_coders,rpn,roi_head,oriented_rcnn,hodnet}.py`,
`tests/models/test_hodnet_checkpoint.py` (local only)

Inference for Oriented R-CNN and for [[HOD-Net]], the two-branch, multi-scale detector of the
STAR toolkit. Training is not ported yet ([[Phase 3 Detector]], open points).

## Conventions

- Images: `(3, H, W)` RGB, values 0–255. `OrientedRCNN.preprocess` normalises with the
  ImageNet mean and std and pads to a multiple of 32.
- Boxes: le90 `(cx, cy, w, h, angle)` in pixels, continuous coordinates
  ([[ADR-0006 Box coordinate and angle conventions]]).
- Labels: **1..C**, with 0 for background. `class_logits` is `(N, C + 1)` with the
  background first. mmdet puts background last; the converter reorders the classifier
  ([[eosgg.models.convert]]).

## Public API

| Module | Names |
| --- | --- |
| `anchors` | `AnchorGenerator(strides, ratios, scales)`: `num_anchors`, `grid_anchors(sizes, device)` (HBB anchors, `(x1, y1, x2, y2)`, mmdet order) |
| `coders` | `MidpointOffsetCoder` (oriented RPN: 6 deltas, dw/dh clamped to ±log(1000/16), da/db to ±0.5), `DeltaXYWHACoder` (RoI head: projected centres, edge swap, optional `max_shape` clamp); both `encode` / `decode` |
| `rpn` | `RPNTestConfig(nms_pre=2000, max_per_img=2000, iou_threshold=0.8, min_box_size=0)`, `OrientedRPNHead`: `forward`, `anchors`, `predict`, `proposals` |
| `roi_head` | `RoITestConfig(score_thr=0.05, iou_threshold=0.1, max_per_img=2000)`, `Detections` (boxes, scores, labels, class_logits, proposal_index; `index`, `cat`), `RotatedRoIExtractor`, `RotatedBBoxHead`, `multiclass_nms_rotated`, `OrientedRoIHead.predict` |
| `oriented_rcnn` | `OrientedRCNNConfig` (HOD-Net defaults), `OrientedRCNN`: `preprocess`, `features`, `predict`, `detect(images) -> list[Detections]`; `hodnet_branch(num_classes=48)` |
| `hodnet` | `HODNetConfig`, `HODNet(full, coarse, config)`: `detect(image) -> Detections`, `detect_patches(image, size, gap, padding) -> (windows, list[Detections])` (Phase 5); `merge_detections`, `SPLIT_PADDING` |

## Oriented R-CNN (one branch)

1. Swin-L ([[eosgg.models.backbones]]) → FPN P2–P6 ([[eosgg.models.necks]]).
2. **Oriented RPN**: 3 anchors per location (ratios 0.5/1/2, scale 8). For each level, the
   top 2000 by score are kept (a stable sort, so ties keep mmdet's order), then decoded with
   the midpoint-offset coder. NMS runs on the *horizontal* hulls (torchvision
   `batched_nms`, IoU 0.8, level as the batch index), as mmrotate does, and the top 2000
   proposals are kept.
3. **RoI head**: rotated RoI align 7×7 ([[eosgg.ops.roi_align_rotated]]) on P2–P5. The level
   is `floor(log2(sqrt(w·h) / 16))`, clamped to 0–3 (`finest_scale=16`, HOD-Net's setting;
   mmdet's default is 56). Then two shared FCs (4096), a classifier and a class-agnostic
   DeltaXYWHA regressor.
4. **Multi-class NMS**: drop scores ≤ 0.05, run a per-class rotated NMS at 0.1
   ([[eosgg.ops.rotated]]), keep the top 2000.

## HOD-Net (whole images)

A port of `RotatedTwoStageDetector_Mul.simple_test`
(`legacy/maskrcnn_benchmark/modeling/detector/two_stage_RS_multi_12.py`):

- **Small images** (longest side ≤ 1024): a single padded tile goes through the *full*
  branch.
- **Large images**: the image is halved (`>> 1`) until its longest side fits in a tile, and
  each halving is a level (bilinear `F.interpolate` from the original). Each level is tiled
  at 1024 px with a 200 px gap (`img_rate_thr` 0.6, from [[eosgg.data.tiling]]), and tiles
  are padded with the legacy value, about the mean colour. Level 0 (half resolution) uses the
  *full* branch; coarser levels use the *coarse* (`_d2`) branch.
- **Full-resolution refinement**: on level 0, a tile with a ship detection also runs its
  four full-resolution 1024 px tiles through the full branch. Two legacy quirks are kept:
  only ship triggers it (`refine_classes=(1,)`), and only when the scale is exactly 2
  (even image width).
- **Merging**: tiles within a level are merged with a per-class rotated NMS at 0.4, then
  levels are merged the same way. Boxes are mapped back to original pixels.

## Addition: input padding (Phase 4b, 2026-12-20 15:09 +0100, `e6b1b73`)

`HODNet.detect(image, size_divisor=1)`: after normalisation the image is padded with zeros at
the bottom and right to a multiple of `size_divisor`. The legacy SGDet test pipeline pads the
full-resolution image to 32 (`Pad(size_divisor=32)`), which changes the tiling and so the
detections; [[eosgg.models.sgg]] passes 32. The default 1 keeps the Phase 3 behaviour.

## Verification

| Check (date) | Result |
| --- | --- |
| Tiny random parts vs mmdet / mmrotate (2026-12-20 03:42–03:45 +0100) | anchors exact; coders within 1e-4 (encode) and 1e-3 px (decode); proposals and detections identical in content and order |
| Branch 0 with real weights, 512 px crop of 0717 (2026-12-20 03:48 +0100) | 2000 proposals in the same order; 50 detections, scores within 4e-6 |
| Full HOD-Net, real weights, whole 0717 (3764×3448) vs legacy `simple_test` (2026-12-20 04:19 +0100) | same 856 detections, scores within 1.5e-5, IoU above 0.99998 |
| `eosgg detector predict` on the converted checkpoint, same image (2026-12-20 13:53 +0100) | same 856 detections, scores within 1.5e-5 (TF32 off) |

GPU timing on the RTX PRO 5000, whole image 0717: **18 s** in full fp32, **11 s** with TF32.
TF32 moves scores by about 1e-3, enough to add or drop detections at the 0.05 threshold, so
it is opt-in (`--tf32`).

## Known behaviour

- The midpoint-offset coder can produce zero-height boxes. Image 0717 gives two (one box,
  two classes), and legacy gives the same two.
- A midpoint-coder round trip is ambiguous for boxes within about 0.1 rad of the axes. This
  is an mmrotate property and is documented by a test.
- ~~Tile windows are enumerated row-major (legacy: column-major). This only matters for exact
  score ties during merging.~~ Wrong for the HBB HOD-Net, which refines only the last tile of
  each batch: the order decides which tiles are refined. Fixed in Phase 4c (2026-12-20 18:59 +0100, `5efd5f4`):
  windows are now column-major, like the legacy `get_sliding_window`.

## Addition: shared box-head embeddings (Phase 4, 2026-12-20 14:24 +0100, `cab0968`)

`RotatedBBoxHead.shared(roi_features)` returns the `(K, fc_out_channels)` output of the two
shared FC layers (4096-d for HOD-Net); `forward` now calls it before the classifier and
regressor. The relation head ([[eosgg.models.relation]]) uses it for object and union features,
as the legacy relation head reads them from the detector's RoI head.

## Addition: horizontal-box HOD-Net (Phase 4c, 2026-12-20 17:53–18:37 +0100)

`58cb5cc`, `b8f3086`, `09b050d`, `0188f52`. The HBB HOD-Net is a Swin-L + FPN Faster R-CNN
per branch, from the toolkit's `legacy/lib_mmdet` (the mmdet fork it installs) and
`TwoStageDetector_RS_HBB` (`two_stage_RS_HBB.py`).

| Module | Names |
| --- | --- |
| `two_stage` | `BoxType = Literal["obb", "hbb"]`, `DetectorConfig` (protocol), `TwoStageDetector`: Swin, FPN, normalisation, padding and the `preprocess` / `features` / `predict` / `detect` flow shared by both detectors; `box_type` attribute. Proposals are clamped to each image's size. |
| `coders` | `DeltaXYWHBBoxCoder` (mmdet, `wh_ratio_clip = 16/1000`, optional `max_shape` clamp) |
| `rpn` | `RPNHead` (4 deltas per anchor), `HBB_RPN_TEST = RPNTestConfig(nms_pre=1000, max_per_img=1000, iou_threshold=0.7)`; `RPNHead` and `OrientedRPNHead` share `_RPNBase` (convolutions, anchors, top-k) |
| `roi_head` | `RoIExtractor`, `BBoxHead` (shared 2-FC, class-specific regressor), `multiclass_nms` (lib_mmdet `large=True`: also returns the proposal index, for the logits, and the per-class boxes of every kept detection), `StandardRoIHead`, `HBB_ROI_TEST = RoITestConfig(0.05, 0.5, 100)`; `Detections.boxes_per_class` `(N, C + 1, 4)` or `None` |
| `faster_rcnn` | `FasterRCNNConfig`, `FasterRCNN(TwoStageDetector)`, `hbb_branch(num_classes=48)` |
| `hodnet` | `HBB_HODNET = HODNetConfig(tile_batch_size=4, exact_scales=True, refine_last_tile_only=True, large_image_side=10000)`; `HODNet(full, coarse)` without a config picks `HBB_HODNET` for horizontal branches and rejects mixed branches (`0188f52`, 18:37 +0100) |

**`boxes_per_class` layout.** Column 0 is a copy of class 1 and columns 1..48 are the classes:
the legacy `boxes_per_cls` keeps mmdet's 48 class columns and prepends one, and the toolkit's
`pos_HBB` reorder (background first) is applied to the scores only.

**Legacy HBB tiling differences** (exposed by `HODNetConfig`): levels halve the image size as
floats (exact power-of-two scales), tiles run four per batch (one per batch above 10,000 px),
and the refinement trigger is read only from the last tile of each batch.

**Parity** (`tests/models/test_faster_rcnn.py`, `test_hbb_checkpoint.py`, local only): tiny
random RPN and RoI heads match lib_mmdet; on test image 0701 the converted
`HBB_swin_L_OBD.pth` gives the same 169 detections as the legacy run, IoU ≥ 0.99998, scores
within 5.8e-6, boxes within 7.3e-4 px, per-class boxes within 9.8e-4 px, logits within 2.5e-4.

## Addition: split-patch detection (Phase 5, 2026-12-21 12:06 +0100, `3b099d5`)

`HODNet.detect_patches(image, size=1024, gap=200, padding=SPLIT_PADDING)` skips the pyramid.
It cuts the image into the full-resolution windows of mmrotate's single-scale DOTA split
(`sliding_windows`, [[eosgg.data.tiling]]), runs each one through the **full** branch alone
(the small-image path of `detect`), and returns the `(K, 4)` int64 windows plus one
`Detections` per window, shifted to image pixels and **not merged**. This is how mmrotate
scores a detector on a split dataset, as used for the patch-level mAP in
[[Phase 5 Evaluation]].

Windows past the image are padded with `SPLIT_PADDING`, the RGB value `(124, 116, 104)` (BGR
`(104, 116, 124)`) that the split tool pads patches with, normalised like the image. The
whole-image pyramid uses the legacy tile padding instead. Tiles run in batches of
`tile_batch_size`. Tests: `test_detect_patches_runs_every_full_resolution_window_without_merging`,
`test_detect_patches_pads_with_the_split_tool_value` (`tests/models/test_hodnet.py`).
