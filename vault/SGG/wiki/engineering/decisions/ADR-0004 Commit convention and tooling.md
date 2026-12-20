---
type: decision
title: "ADR-0004 Commit convention and tooling"
status: accepted
created: 2026-12-20T01:46+01:00
updated: 2026-12-20T01:46+01:00
tags:
  - engineering
  - decision
  - adr
related:
  - "[[Project Rules]]"
  - "[[Phase 0 Rules and restructure]]"
---

# ADR-0004: Commit convention and quality tooling

## Context

The upstream history uses free-form messages (for example `STAR0306-1` and
`Update README.md`), and the code has no enforced style, typing or docstrings.

## Decision

- **Commits** are atomic, with a `<type>: <description>` header. The types are `feat`, `fix`,
  `tweak`, `refactor`, `perf`, `docs`, `test`, `dev` and `chore`. `scripts/check_commit_msg.py`
  enforces this as a `commit-msg` hook.
- **Ruff** handles formatting and linting, with `D` (Google docstrings) and `ANN` (full
  annotations) enabled.
- **mypy** runs with `disallow_untyped_defs` and `disallow_incomplete_defs`.
- **pytest** handles tests, and **pre-commit** wires everything together. Ruff and mypy run as
  local `uv run` hooks, so they use the versions pinned in `uv.lock`.
- The vault's `.raw/` (content-addressed captures) and `.obsidian/` are excluded from the
  hygiene hooks so their bytes never change.

## Consequences

- Every contribution is typed, documented and consistently formatted from day one.
- Ported legacy code needs real cleanup, not just a mechanical copy. See [[Project Rules]].
