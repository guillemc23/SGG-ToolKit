---
type: decision
title: "ADR-0001 Fresh src package with legacy reference"
status: accepted
created: 2026-12-20T01:46+01:00
updated: 2026-12-20T01:46+01:00
tags:
  - engineering
  - decision
  - adr
related:
  - "[[Package Architecture]]"
  - "[[Phase 0 Rules and restructure]]"
---

# ADR-0001: Fresh src package with a legacy reference

## Context

The upstream [[SGG-ToolKit]] combines a `maskrcnn_benchmark` code base with three vendored
OpenMMLab forks (`mmrote_RS`, `mmdetection_RS`, `lib_mmdet`, about 3,000 files), committed
compiled extensions and caches, and no consistent style. Refactoring it in place would keep
that layout and make clean, typed and documented modules hard to tell apart from unported ones.

## Decision

- Create a new package, `eosgg`, under `src/eosgg/`.
- Move all upstream code into `legacy/` with `git mv`, keeping its history.
- Port modules into `eosgg` one at a time. Each port is cleaned up, typed, docstringed and
  tested.
- `eosgg` never imports from `legacy/`. `legacy/` is deleted when the last phase is done.

## Consequences

- There is a clear line between finished code and reference code.
- For a while the repository holds both trees. Ruff, mypy and the pre-commit hooks exclude
  `legacy/`.
- Parity tests need reference outputs from the legacy environment. They are dumped once as
  fixtures under `tests/fixtures/`.
