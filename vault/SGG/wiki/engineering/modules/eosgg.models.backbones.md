---
type: module
title: "eosgg.models.backbones"
status: stable
created: 2026-12-20T13:55+01:00
updated: 2026-12-20T13:55+01:00
tags:
  - engineering
  - module
  - models
  - backbone
related:
  - "[[Phase 3 Detector]]"
  - "[[eosgg.models.convert]]"
  - "[[eosgg.models.necks]]"
  - "[[HOD-Net]]"
---

# `eosgg.models.backbones`

**File:** `src/eosgg/models/backbones/swin.py` · **Added:** `67e48e3` (2026-12-20 03:35 +0100)
· **Tests:** `tests/models/test_swin.py`

The Swin Transformer backbone of [[HOD-Net]], built from torchvision's Swin blocks, with the
same outputs as mmdet's `SwinTransformer`.

## Public API

| Name | Notes |
| --- | --- |
| `SwinConfig` | frozen dataclass: `embed_dim`, `depths`, `num_heads`, `window_size`, `mlp_ratio`, `drop_path_rate`, `use_checkpoint`; defaults are **Swin-L** (192, 2-2-18-2, 6-12-24-48, window 7, drop path 0.2). `out_channels` gives the four stage widths |
| `SwinBackbone(config)` | `forward(images (B, 3, H, W) normalised) -> [C2, C3, C4, C5]` at strides 4, 8, 16, 32 |
| `swin_large(drop_path_rate=0.2, use_checkpoint=False)` | the HOD-Net configuration |
| `WindowAttention` | torchvision `ShiftedWindowAttention` that always shifts (mmdet behaviour) |
| `window_attention(...)` | the functional form, with SDPA, relative-position bias and the shift mask |

## Design

- **torchvision module tree.** `features.0` is the patch embedding, `features.1/3/5/7` the
  stages, `features.2/4/6` the patch-merging layers, so torchvision ImageNet weights load
  as they are (useful for training from scratch later). `norms.0..3` are the per-stage
  LayerNorms mmdet applies to the outputs, the same layout oriented-det uses
  ([[Reference oriented-det]]).
- **Always shift.** torchvision skips the shift when a padded map fits in one window; mmdet
  shifts and masks anyway. The two disagree for inputs of about 224 px or smaller; eosgg
  follows mmdet.
- **Corner padding.** Inputs are zero-padded at the bottom and right to a multiple of the
  patch size, as mmdet does; torchvision's strided convolution would drop the remainder.
- **Attention** uses `scaled_dot_product_attention` with an additive bias (relative position
  plus mmdet's −100 shift mask). It matches mmdet's explicit softmax to rounding.
- **Activation checkpointing** per block when `use_checkpoint=True`, for training memory.

## Weight conversion

`convert_swin` in [[eosgg.models.convert]] maps mmdet names to this tree. The one
non-trivial step is patch merging: mmdet's `nn.Unfold` orders the 4C channels as
`c·4 + 2·row + col`, torchvision concatenates the four quadrants as `(row + 2·col)·C + c`,
so the reduction weight's input columns and the norm are permuted.

## Legacy source

`legacy/mmdetection_RS/mmdet/models/backbones/swin.py` (mmdet 2.26), as configured in
`legacy/configs/RSOBB/STAR_obb_sgdet.py`.

## Verification

| Check (date) | Result |
| --- | --- |
| Tiny random Swin (embed 8, depths 2-2-2-2) vs mmdet, 2 input sizes including the no-shift case (2026-12-20 03:35 +0100) | all four outputs within 1e-4 |
| Real HOD-Net weights, 512 px crop of test image 0717 (2026-12-20 03:48 +0100) | FPN outputs within 8e-6 (see [[eosgg.models.necks]]) |
