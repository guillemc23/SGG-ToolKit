---
type: decision
title: "ADR-0006 Box coordinate and angle conventions"
status: accepted
created: 2026-12-20T02:11+01:00
updated: 2026-12-20T02:11+01:00
tags:
  - engineering
  - decision
  - adr
related:
  - "[[eosgg.ops.obb]]"
  - "[[eosgg.structures.box_list]]"
  - "[[Phase 1 Structures and ops]]"
---

# ADR-0006: Box coordinate and angle conventions

## Context

The legacy code mixes two conventions. `maskrcnn_benchmark` uses pixel-inclusive boxes
(`TO_REMOVE = 1`, so width is `x2 - x1 + 1`), while mmdet 2.x and mmrotate use continuous
coordinates. The published STAR detector checkpoints were trained with mmrotate's `le90`
oriented boxes (`version='le90'` in `legacy/configs/RSOBB/`).

## Decision

- **Continuous coordinates everywhere.** HBBs are `(x1, y1, x2, y2)` with width `x2 - x1`;
  image size is `(width, height)`; pixel centres are at `i + 0.5`.
- **OBBs are `(cx, cy, w, h, angle)`, le90.** The angle is in radians in `[-π/2, π/2)`, and
  `w ≥ h` with `w` along the angle direction.
- **Rotation sense:** corner = centre + R(angle) · (±w/2, ±h/2) in image coordinates (y down).
  This is the same as mmrotate `obb2poly_le90` and mmcv's `clockwise=True` operators.
  `roi_align_rotated` defaults to `clockwise=True` accordingly.

## Consequences

- The published checkpoints and the STAR annotations can be used without converting angles.
- IoU values and evaluation numbers can differ very slightly from the legacy
  `maskrcnn_benchmark` code paths that added `+1`. Phase 5 parity checks on the SGG metrics will
  quantify this.
- Every tensor-taking docstring must state its box format (see [[Project Rules]]).
