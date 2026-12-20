---
type: engineering
title: "Phase 0 Rules and restructure"
status: evergreen
created: 2026-12-20T01:46+01:00
updated: 2026-12-20T02:00+01:00
tags:
  - engineering
  - changelog
  - phase-0
related:
  - "[[Project Rules]]"
  - "[[Package Architecture]]"
  - "[[ADR-0001 Fresh src package with legacy reference]]"
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[ADR-0003 Python 3.12 modern stack]]"
  - "[[ADR-0004 Commit convention and tooling]]"
---

# Phase 0: rules, tooling and restructure

**Date:** 2026-12-20 01:32 to 01:46 +0100 · **Outcome:** project rules in force, `eosgg` skeleton installed, upstream
code moved to `legacy/`.

## What changed

- **Restructure:** the upstream code moved to `legacy/` (`maskrcnn_benchmark`, `mmrote_RS`,
  `mmdetection_RS`, `lib_mmdet`, `csrc_backup`, `tools`, `configs`, `Scripts`, `extra`,
  `docker`, the demo scripts, `setup.py`, the conda environment files, `requirements/`,
  `Setup.ipynb`, `INSTALL.md` and the upstream `README.md`). About 1,700 tracked artifacts were
  untracked: `.so`, `__pycache__`, graphify caches, marimo session state, and the apex/cocoapi
  archives.
- **Package:** a `src/eosgg/` skeleton with the `structures`, `ops`, `data`,
  `models/{detectors,relation}`, `engine`, `evaluation` and `cli` subpackages, each with a module
  docstring, plus `py.typed`.
- **Environment:** `pyproject.toml` was rewritten for `uv_build`, Python 3.12, and the runtime
  dependencies torch, torchvision, numpy, h5py, pyyaml and tqdm. The dev group has ruff, mypy,
  pytest and pre-commit. The lockfile has no `mm*`, apex or torch-scatter/torch-sparse.
- **Rules:** `CONTRIBUTING.md`, `CLAUDE.md` and the [[Project Rules]] note.
- **Tooling:** ruff (`D` + `ANN`), mypy, pytest, pre-commit hygiene hooks, and the commit-msg
  checker with its tests (28 tests passing).
- **Vault:** the vault is now tracked in git, with PDFs and `inbox/` kept local. This
  engineering section was added.

## Commits

| Hash | Date | Message |
| --- | --- | --- |
| `756278f` | 2026-12-20 01:32 +0100 | chore: move upstream toolkit code to legacy/ |
| `cc83113` | 2026-12-20 01:32 +0100 | chore: untrack build artifacts, caches and vendored archives |
| `c68ad8b` | 2026-12-20 01:32 +0100 | chore: remove duplicate category info json |
| `ecfff28` | 2026-12-20 01:32 +0100 | chore: update gitignore for python, uv and data artifacts |
| `b6a8e69` | 2026-12-20 01:33 +0100 | docs: add contributing guide with uv, ruff and commit rules |
| `f2c6d3e` | 2026-12-20 01:33 +0100 | docs: add claude.md project instructions |
| `192b4c7` | 2026-12-20 01:33 +0100 | chore: rewrite pyproject for eosgg src layout on python 3.12 |
| `c5b0c2a` | 2026-12-20 01:40 +0100 | feat: add eosgg package skeleton |
| `8b5cfd3` | 2026-12-20 01:40 +0100 | chore: move star overview notebook to notebooks/ |
| `79bd875` | 2026-12-20 01:40 +0100 | dev: configure ruff lint and format rules |
| `96ba1a8` | 2026-12-20 01:42 +0100 | dev: add pre-commit hooks and commit message check |
| `92ff4e6` | 2026-12-20 01:42 +0100 | chore: fix trailing whitespace and final newlines in docs and data |
| `2783b9b` | 2026-12-20 01:42 +0100 | fix: run file hooks only at the pre-commit stage |
| `da11df6` | 2026-12-20 01:42 +0100 | dev: add mypy type checking |
| `971ac32` | 2026-12-20 01:42 +0100 | test: add package import smoke test |
| `5f0a54e` | 2026-12-20 01:43 +0100 | test: add commit message checker tests |
| `cab37af` | 2026-12-20 01:43 +0100 | docs: rewrite readme for eosgg |
| `9212c3d` | 2026-12-20 01:43 +0100 | fix: exclude vault raw captures and obsidian state from hooks |
| `aaedce3` | 2026-12-20 01:43 +0100 | docs: add obsidian knowledge vault |

This note was added in `ebe5b49` (2026-12-20 01:46 +0100).

## Deviations from the plan

- The dev dependencies, mypy included, were added in the pyproject commit, so the lockfile only
  needed generating once.
- Extra atomic commits were needed: the duplicate JSON removal, the notebook move, the
  whitespace fixes, and two hook fixes (stage scoping, and excluding the vault's `.raw/` and
  `.obsidian/`).
- The pre-commit hooks pass `--force-exclude` to ruff, because pre-commit passes explicit
  paths, which would otherwise bypass `extend-exclude`.
- `datasets/Category_Type_Info.json` holds Visual Genome categories, not STAR ones. It is kept
  for now and will be reviewed in Phase 2.

## Follow-ups (2026-12-20 01:59 to 02:00 +0100)

These were made on `gui-dev` after Phase 0 and before Phase 1 branched off.

| Hash | Date | Message |
| --- | --- | --- |
| `ce62f1d` | 2026-12-20 01:59 +0100 | chore: add apache 2.0 license |
| `ff78832` | 2026-12-20 01:59 +0100 | docs: require typer for command-line interfaces |
| `b63a868` | 2026-12-20 02:00 +0100 | docs: require date and time on every vault entry |
| `d9f7f5a` | 2026-12-20 02:00 +0100 | refactor: port commit message checker to typer |
| `4651d1b` | 2026-12-20 02:00 +0100 | docs: clarify typer help text and exit conventions |

- `LICENSE` is the canonical Apache-2.0 text, byte-identical to `legacy/mmrote_RS/LICENSE`
  (sha256 `c71d239df917…`).
- New rules: Typer for every CLI ([[ADR-0005 Typer for command-line interfaces]]), and a
  date and time on every vault entry (see [[Project Rules]]).
- `scripts/check_commit_msg.py` now uses Typer, and typer was added to the dev group.

## Open items

- ~~Add the Apache-2.0 `LICENSE` file.~~ Done in `ce62f1d` (see follow-ups).
- `DATASET.md` still points at `maskrcnn_benchmark/config/paths_catalog.py`. It will be
  rewritten in Phase 2.
- Recreate the legacy (MMCV) environment once, to dump parity fixtures for Phase 1.
