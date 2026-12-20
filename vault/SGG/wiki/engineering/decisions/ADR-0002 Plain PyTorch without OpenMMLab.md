---
type: decision
title: "ADR-0002 Plain PyTorch without OpenMMLab"
status: accepted
created: 2026-12-20T01:46+01:00
updated: 2026-12-20T01:46+01:00
tags:
  - engineering
  - decision
  - adr
related:
  - "[[HOD-Net]]"
  - "[[Package Architecture]]"
  - "[[Phase 0 Rules and restructure]]"
---

# ADR-0002: Plain PyTorch without OpenMMLab, apex or CUDA extensions

## Context

The legacy stack pins `mmcv-full==1.6`, `mmdet==2.26` and a forked `mmrotate`, plus apex,
torch-scatter/torch-sparse and a custom `maskrcnn_benchmark._C` extension. These pins tie the
project to old torch and CUDA versions and need fragile builds, and the upstream install notes
also ask users to overwrite `site-packages/mmdet` by hand. MMCV and MMRotate provide the
[[HOD-Net]] detector (Swin-L + Oriented R-CNN) and the rotated ops (`box_iou_rotated`,
`nms_rotated`, `RoIAlignRotated`).

## Decision

- Use only `torch` and `torchvision` for models and ops.
- HBB ops come from `torchvision.ops` (`nms`, `batched_nms`, `roi_align`, `box_iou`).
- Rotated ops are written in pure torch: polygon-clipping IoU, NMS built on that IoU, and
  `grid_sample`-based RoIAlignRotated.
- The detector is ported: Swin-L comes from `torchvision.models.swin_transformer`, the FPN from
  `torchvision.ops.FeaturePyramidNetwork`, and the Oriented RPN and RoI head are reimplemented.
- A weight converter maps the published mmrotate checkpoints onto `eosgg` modules.
- `torch.amp` replaces apex. Relation heads that need graph ops use pure-Python
  `torch-geometric` as an optional extra.

## Consequences

- No compile step, and the package installs with `uv sync` alone.
- Pure-torch rotated ops may be slower than the MMCV CUDA kernels. A `perf:` follow-up can
  optimise them if profiling shows they are a bottleneck.
- Numerical parity with the paper must be shown with parity tests against fixtures from the
  legacy stack.
