---
type: decision
title: "ADR-0003 Python 3.12 modern stack"
status: accepted
created: 2026-12-20T01:46+01:00
updated: 2026-12-20T02:45+01:00
tags:
  - engineering
  - decision
  - adr
related:
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[Phase 0 Rules and restructure]]"
---

# ADR-0003: Python 3.12 and a modern dependency stack

## Context

The legacy environment needs Python 3.8 to 3.10, torch 1.7 to 2.0 and numpy 1.23, because
mmcv-full 1.x requires them. Once OpenMMLab is gone
([[ADR-0002 Plain PyTorch without OpenMMLab]]), those constraints no longer apply.

## Decision

- `requires-python = ">=3.12"`, pinned to 3.12 in `.python-version`.
- Use current torch, torchvision and numpy 2.x releases, as resolved in `uv.lock` (at the time
  of writing, torch 2.16 and numpy 2.5).

## Update (2026-12-20 02:45 +0100)

The project now targets **Python 3.13** with torch 2.16.0 + CUDA 13.2 wheels from the PyTorch
`cu132` index (commits `613abce` and `a6c683e`). ruff and mypy target 3.13. The rest of the
decision is unchanged.

## Consequences

- Modern typing syntax (`X | None`, builtin generics) is available everywhere.
- Metrics may differ slightly from the paper because of library and kernel changes. Parity
  tests use tolerances, and any gap is recorded in the phase changelogs.
