---
type: decision
title: "ADR-0005 Typer for command-line interfaces"
status: accepted
created: 2026-12-20T02:00+01:00
updated: 2026-12-20T02:00+01:00
tags:
  - engineering
  - decision
  - adr
related:
  - "[[Project Rules]]"
  - "[[Phase 0 Rules and restructure]]"
---

# ADR-0005: Typer for command-line interfaces

## Context

The legacy toolkit drives everything through `argparse` scripts (`tools/relation_train_net.py`
and others) plus yacs overrides passed as positional arguments. `eosgg` will need several CLIs:
weight conversion, training, evaluation and dataset preparation. We want type-checked,
self-documenting CLIs that match the rule that everything is typed.

## Decision

- Every CLI, including dev scripts in `scripts/`, uses Typer.
- Each CLI has an explicit `app = typer.Typer(...)` with commands registered by
  `@app.command(help=...)`. `typer.run` is not used.
- Arguments and options are declared with `typing.Annotated[..., typer.Argument/Option(...)]`,
  never with the old default-value style.
- The short user-facing help goes in `help=`. The function keeps a full Google docstring, because
  Typer would otherwise print the `Args:` sections verbatim.
- Failures raise `typer.Exit(code=...)`, and errors are written with `typer.echo(..., err=True)`.
- Package CLIs live in `eosgg.cli` and are exposed through `[project.scripts]`. typer becomes a
  runtime dependency when the first such command is added. Until then it is a dev dependency,
  used by `scripts/check_commit_msg.py`.

## Consequences

- CLI parameters are typed, so mypy checks them, and their help is generated from the code.
- `typer.testing.CliRunner` makes CLIs easy to test (see `tests/scripts/`).
- typer (and the click it bundles) becomes a runtime dependency once `eosgg.cli` ships commands.
