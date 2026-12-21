---
type: module
title: "eosgg.models.convert"
status: stable
created: 2026-12-20T13:55+01:00
updated: 2026-12-20T18:59+01:00
tags:
  - engineering
  - module
  - models
  - checkpoint
related:
  - "[[Phase 4c HBB]]"
  - "[[eosgg.models.sgg]]"
  - "[[Phase 4 Relation]]"
  - "[[Phase 3 Detector]]"
  - "[[ADR-0008 Detector port and checkpoint conversion]]"
  - "[[eosgg.models.detectors]]"
  - "[[eosgg.cli]]"
---

# `eosgg.models.convert`

**File:** `src/eosgg/models/convert.py` · **Added:** `67e48e3` (Swin, 03:35), `52b7312` (FPN,
03:37), `87266e5` (heads and HOD-Net loading, 03:48), `f8fccfd` (saving, 04:19), all on
2026-12-20 +0100 · **Tests:** `tests/models/test_*`, `tests/cli/test_detector_cli.py`

Converts mmdet 2.x / mmrotate 0.3 state dicts into eosgg modules, and loads and saves HOD-Net
checkpoints. No mmcv is needed: checkpoints are read with `torch.load(weights_only=True,
mmap=True)`.

## Public API

| Function | Notes |
| --- | --- |
| `strip_prefix(state, prefix)` | sub-dict of one component (`backbone.`, `roi_head_d2.`, ...) |
| `convert_swin(state)` | mmdet `SwinTransformer` → `SwinBackbone`; permutes patch merging (see [[eosgg.models.backbones]]) and rebuilds `relative_position_index` |
| `convert_fpn(state)` | mmdet `FPN` → torchvision FPN names |
| `convert_rpn_head(state)` | `rpn_conv` / `rpn_cls` / `rpn_reg`, unchanged |
| `convert_roi_head(state, class_order)` | `bbox_head.shared_fcs`, `fc_cls`, `fc_reg`. Moves the background row first and reorders classes when `class_order` is given |
| `convert_oriented_rcnn(state, branch, class_order)` | one whole branch; `branch` is the key suffix (`""` or `"_d2"`) |
| `load_mmdet_checkpoint(path)` | `(state_dict, meta)` |
| `load_hodnet_branch(path, branch, class_names)` | one `OrientedRCNN` |
| `load_hodnet(path, class_names, config)` | a full `HODNet` from either the mmrotate or the eosgg format |
| `save_hodnet(model, path, class_names)` | eosgg format: `{"format": "eosgg-hodnet-v1", "full", "coarse", "classes"}` |
| `infer_config(state)` | reads `OrientedRCNNConfig` (Swin width and depths, heads, FC width, class count) from eosgg tensor shapes |

## Class order

`class_names` (or the CLI's `--annotations` cache) gives the eosgg vocabulary order. The
checkpoint's `meta["CLASSES"]` names each mmdet output row, and `convert_roi_head` permutes
the rows to match. If a name is missing from either side, conversion fails rather than
mixing up classes. For the published checkpoint the two orders are already the same.

## Real checkpoint (2026-12-20 13:50 +0100)

`eosgg detector convert /mnt/d/star/weights/OBB_swin_L_OBD.pth checkpoints/hodnet_obb_swin_l.pt
--annotations data/processed/star_sgg.h5` takes 24 s and 4 GB RAM. It turns the 4.27 GB
mmrotate file (which includes optimizer state) into a 2.14 GB eosgg checkpoint with 48
classes. `checkpoints/` is git-ignored. The converted file gives the same detections as
loading the mmrotate file directly ([[eosgg.models.detectors]]).

## Relation head conversion (Phase 4, 2026-12-20 14:38 +0100, `46c54de` and `506a90e`)

| Function | Role |
| --- | --- |
| `convert_rpcm_predictor(state)` | drops the predictor modules RPCM never calls (`RPCM_UNUSED`: `project_head2`, `linear_rel_rep2`, `norm_rel_rep2`, `linear_pred`) |
| `convert_relation_head(state, allowed_pairs)` | `roi_heads.relation.*` → `RelationHead` names: `union_feature_extractor.rect_conv.` → `rect_conv.`, `CF.` or `PPG.` → `ppg.`, `predictor.` kept; adds `semantic_filter.allowed`. Skips `box_feature_extractor`, `union_feature_extractor.feature_extractor`, `CF_HBB`, `PPG_HBB`. Raises `KeyError` on any other key or when no PPG weights are present |

Building and saving the whole model is in [[eosgg.models.sgg]] (`load_rpcm_checkpoint`,
`save_sgg`, `load_sgg`).

## Addition: horizontal boxes (Phase 4c, 2026-12-20 18:03 and 18:36 +0100, `09b050d`, `e6d5dc2`)

- `box_type_of(state)` reads the box type from the RoI regressor width (5 deltas per class:
  oriented, class-agnostic; 4 per class: horizontal). `build_detector(state)` builds an
  `OrientedRCNN` or a `FasterRCNN` from it; `infer_config` returns the matching config.
- `load_hodnet_branch` refuses to reorder the classes of an HBB checkpoint (its regressor is
  class-specific and not reordered); `HBB_swin_L_OBD.pth` is already in the vocabulary order.
- `convert_relation_head(state, allowed_pairs, box_type="obb")` reads `CF.` / `PPG.` for
  oriented checkpoints and `CF_HBB.` / `PPG_HBB.` for horizontal ones, skipping the other
  family. The `LHBB_RPCM_*.pth` files hold `CF` and `CF_HBB` but no `PPG*` keys; their
  `CF_HBB` weights equal `relation_head/best_model_HBB.pth`, which the legacy `PPG_HBB` loads
  when it is built (checked 2026-12-20 18:34 +0100 on all three).
