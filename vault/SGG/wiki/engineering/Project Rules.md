---
type: engineering
title: "Project Rules"
status: evergreen
created: 2026-12-20
updated: 2026-12-20
tags:
  - engineering
  - rules
related:
  - "[[Package Architecture]]"
  - "[[ADR-0004 Commit convention and tooling]]"
---

# Project Rules

This page summarises the binding rules for the `eosgg` codebase. The source of truth is
`CONTRIBUTING.md` at the repository root. `CLAUDE.md` restates the most important rules for AI
agents.

## Package management

- **uv only**: use `uv add`, `uv add --dev`, `uv remove`, `uv sync` and `uv run <cmd>`.
  `pip install` is never used.
- `uv.lock` is committed together with every dependency change.
- **Forbidden dependencies**: MMCV, MMDetection, MMRotate (any `mm*`), apex, and compiled
  C++/CUDA extensions. See [[ADR-0002 Plain PyTorch without OpenMMLab]].

## Code quality

| Rule | Enforced by |
| --- | --- |
| Formatting, line length 100 | `ruff format` |
| Lint (pycodestyle, pyflakes, isort, pyupgrade, bugbear, pathlib, naming) | `ruff check` |
| **Every** function and method has typed parameters and return type | ruff `ANN` + `mypy` (`disallow_untyped_defs`) |
| **Every** module, class, function and method has a Google-style docstring | ruff `D` (google convention) |
| Tests pass | `pytest` |

Docstrings give the shape, dtype and box format of every tensor argument and return value,
for example `(N, 5) as (cx, cy, w, h, angle), le90, radians`. Tests are exempt from `D` but not
from typing.

Run this before every commit (the pre-commit hooks run the same checks):

```bash
uv run ruff format && uv run ruff check --fix && uv run mypy && uv run pytest
```

## Commits

Commits are atomic: one logical change each. Tests go with the code they cover, and formatting
is never mixed with behaviour changes. The header format is `<type>: <description>`:
imperative, lowercase, no trailing period, at most 72 characters. `scripts/check_commit_msg.py`
enforces it through a `commit-msg` hook.

| Type | Use for |
| --- | --- |
| `feat` | New functionality |
| `fix` | Bug fix |
| `tweak` | Small adjustment to existing behaviour |
| `refactor` | Restructuring with no behaviour change |
| `perf` | Performance |
| `docs` | Documentation, including this vault |
| `test` | Tests only |
| `dev` | Developer tooling (ruff, hooks, CI) |
| `chore` | Maintenance (deps, moves, deletions, ignores) |

## Documentation

Every change set updates this vault in its own `docs:` commit:

- an ADR in `engineering/decisions/` for each design decision
- a phase changelog in `engineering/changes/`
- a module note in `engineering/modules/` for each ported module
- an entry at the top of [[log]], plus links in [[index]] and a refresh of [[hot]]
