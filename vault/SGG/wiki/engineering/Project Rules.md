---
type: engineering
title: "Project Rules"
status: evergreen
created: 2026-12-20T01:46+01:00
updated: 2026-12-20T03:28+01:00
tags:
  - engineering
  - rules
related:
  - "[[Package Architecture]]"
  - "[[ADR-0004 Commit convention and tooling]]"
  - "[[ADR-0005 Typer for command-line interfaces]]"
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

## Continuous integration (2026-12-20 03:22 +0100)

GitHub Actions (`.github/workflows/ci.yml`, commit `67c09ed`) runs on every pull request and on
pushes to `main` and `gui-dev`:

- **checks**: `uv sync --locked`, then `ruff format --check`, `ruff check`, `mypy` and `pytest`
  on `ubuntu-latest`. It installs the locked torch 2.16 + cu132 wheels; the runners have no GPU,
  so `tests/ops/test_cuda.py` skips. The MMCV parity fixture is committed, so the parity tests
  run in CI.
- **commit messages**: every non-merge commit a pull request adds is checked with
  `scripts/check_commit_msg.py`, the same script as the `commit-msg` hook.

Actions are pinned to release tags: `actions/checkout@v7` (a major tag) and
`astral-sh/setup-uv@v10.4.2`. setup-uv publishes no floating major tag, so `@v10` does not
resolve and must be bumped to an exact release by hand (fixed 2026-12-20 03:25 +0100). The uv
cache is enabled. In-progress runs for the same branch are
cancelled. The workflow has read-only permissions.

## Command-line interfaces

Every CLI uses **Typer** ([[ADR-0005 Typer for command-line interfaces]]). That means an
explicit `typer.Typer()` app, `Annotated` arguments and options, a short `help=` on
`@app.command`, a full Google docstring on the function, and `typer.Exit(code=...)` for failures.
`argparse` and `typer.run` are not used. Package CLIs live in `eosgg.cli` and are exposed through
`[project.scripts]`.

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

Every entry carries a **date and time**:

- log headers are `## [YYYY-MM-DD HH:MM ±HHMM] <op> | <title>`, from `date '+%Y-%m-%d %H:%M %z'`
- changelog commit tables have a `Date` column with git author times
- frontmatter `created` and `updated` use the form `YYYY-MM-DDTHH:MM±HH:MM`
