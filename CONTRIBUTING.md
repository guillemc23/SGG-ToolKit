# Contributing to eosgg

These rules hold for every change to this repository, whether a person or an AI agent writes it.

## Setup

```bash
uv sync                      # create .venv and install runtime + dev dependencies
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

## Package management: uv only

- Add or remove dependencies with `uv add <pkg>`, `uv add --dev <pkg>` and `uv remove <pkg>`.
  Do not edit dependency lists by hand, and **never** run `pip install`.
- Run every tool through the project environment: `uv run pytest`, `uv run ruff check` and so on.
- Commit `uv.lock` together with every dependency change.

## Dependencies

- Use plain PyTorch and torchvision first. Every new runtime dependency needs a reason, written
  in the commit body.
- The following are **forbidden**: MMCV, MMDetection, MMRotate (and other `mm*` packages), apex,
  and custom C++/CUDA extensions that need compiling.
- **One exception:** `scripts/legacy/` may import `mmcv` to dump parity fixtures. It runs only in
  the separate `.venv-legacy` environment (`scripts/legacy/setup_env.sh`, Python 3.10, torch 1.12,
  mmcv-full 1.6.0). It is never a dependency of eosgg, and the eosgg tests only read the
  fixtures it writes to `tests/fixtures/`.

## Layout

```
src/eosgg/        # the package (src layout)
  structures/     # box containers (HBB / OBB)
  ops/            # geometric ops (IoU, NMS, RoI align), pure PyTorch
  data/           # datasets, transforms, large-image patching
  models/         # detectors/ and relation/ heads
  engine/         # training / inference loops
  evaluation/     # SGG and detection metrics
  cli/            # command-line entry points
tests/            # mirrors src/eosgg
legacy/           # upstream SGG-ToolKit, read-only reference, deleted once ported
vault/SGG/        # Obsidian knowledge vault: design docs, ADRs, changelogs
```

Scripts and entry points belong in `eosgg.cli`, not in top-level scripts. Never import from `legacy/`.

### Command-line interfaces

Build every CLI with [Typer](https://typer.tiangolo.com/), including dev scripts under
`scripts/`. Do not use `argparse`, raw `click` or `sys.argv` parsing.

- Create an explicit `app = typer.Typer(...)` and register commands with `@app.command()`.
  Do not use `typer.run`.
- Declare every argument and option with `typing.Annotated`, for example
  `path: Annotated[Path, typer.Argument(help="...")]`. Do not use the old
  `= typer.Option(...)` default style.
- Give the user-facing help as a short `help=` on `@app.command(...)`. The command function still
  has a full Google-style docstring, which Typer would otherwise print verbatim, `Args:`
  sections included.
- Signal failure by raising `typer.Exit(code=...)`, and write errors with
  `typer.echo(..., err=True)`.
- Package CLIs live in `eosgg.cli` and are exposed through `[project.scripts]`.

## Code style

- Formatting and linting: `uv run ruff format` and `uv run ruff check`. Line length is 100.
- Use `pathlib.Path` rather than `os.path`, and `logging` rather than `print` in library code.
- No wildcard imports and no mutable default arguments.

### Typing

**Every** function and method, public or private, must annotate all of its parameters and its
return type. This includes `__init__`, `forward` and nested helpers, and `-> None` counts.

- Use builtin generics (`list[int]`, `dict[str, Tensor]`) and `X | None`.
- Use `collections.abc` (`Sequence`, `Mapping`, `Callable`, `Iterator`) for abstract inputs.
- Annotate tensors as `torch.Tensor` and give their shape and dtype in the docstring.
- Use `typing.Any` only with a comment that says why.

Ruff (`ANN`) and mypy enforce these rules.

### Docstrings

**Every** module, class, function and method, private ones included, needs a
[Google-style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
docstring:

```python
def box_iou_rotated(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between two sets of oriented boxes.

    Args:
        boxes1: Oriented boxes, shape ``(N, 5)`` as ``(cx, cy, w, h, angle)``,
            angle in radians using the le90 convention.
        boxes2: Oriented boxes, shape ``(M, 5)``, same format as ``boxes1``.

    Returns:
        IoU matrix of shape ``(N, M)``, dtype matching the inputs.

    Raises:
        ValueError: If either input does not have 5 columns.
    """
```

For tensor arguments and return values, give the shape, dtype where it matters, and the box
format or coordinate convention. Ruff (`D`, Google convention) enforces this. Tests are exempt
from docstrings but not from typing.

## Before committing

```bash
uv run ruff format
uv run ruff check --fix
uv run mypy
uv run pytest
```

The pre-commit hooks run the same checks.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main` and `gui-dev`:

- **checks**: `uv sync --locked`, then `ruff format --check`, `ruff check`, `mypy` and `pytest`.
  The runners have no GPU, so the CUDA tests skip. A pull request must be green before merging.
- **commit messages**: every commit the pull request adds must pass
  `scripts/check_commit_msg.py`, the same check as the `commit-msg` hook.

`uv sync --locked` fails if `uv.lock` is out of date, so commit the lockfile with every
dependency change.

## Commits

Each commit is **atomic**: one logical change per commit.

- Code goes in the same commit as the tests that cover it.
- Never mix reformatting or file moves with behaviour changes.
- Every commit should leave the repository in a working state.

### Message format

```
<type>: <description>

<optional body explaining why, wrapped at 72 columns>
```

- `<description>` is imperative and lowercase, with no trailing period, and the header is at
  most 72 characters.
- `<type>` is one of:

| Type       | Use for                                                           |
| ---------- | ----------------------------------------------------------------- |
| `feat`     | New functionality                                                 |
| `fix`      | Bug fix                                                           |
| `tweak`    | Small adjustment to existing behaviour (defaults, params, msgs)   |
| `refactor` | Restructuring with no behaviour change                            |
| `perf`     | Performance improvement                                           |
| `docs`     | Documentation only (including the Obsidian vault)                 |
| `test`     | Tests only                                                        |
| `dev`      | Developer tooling: ruff, hooks, CI, editor config                 |
| `chore`    | Maintenance: dependency bumps, moving or deleting files, ignores  |

Examples:

```
feat: add pure-pytorch rotated box iou
fix: wrap obb angles into le90 range after flip
chore: bump torch to 2.6
```

The `commit-msg` hook (`scripts/check_commit_msg.py`) enforces this format.

### Branches

Name branches `<type>/<short-desc>`, for example `feat/rotated-nms`. Never force-push `main`.

## Documentation in the Obsidian vault

Every change set must also update the vault in `vault/SGG/`. A change is not done until the vault
reflects it.

- `wiki/engineering/decisions/`: one ADR (Context / Decision / Consequences) for each design
  decision.
- `wiki/engineering/changes/`: one changelog per phase, listing commits, what was ported from
  which `legacy/` path, and any deviations.
- `wiki/engineering/modules/`: one note per ported module, covering its public API, tensor and
  box conventions, legacy source and parity-test status.
- With each update, also prepend an entry to `wiki/log.md` (newest first), add links in
  `wiki/index.md` and refresh `wiki/hot.md`.

**Every change is timestamped** with its local date and time, including the UTC offset:

- `wiki/log.md` entries use the header `## [YYYY-MM-DD HH:MM ±HHMM] <op> | <title>`. Get the
  time with `date '+%Y-%m-%d %H:%M %z'`.
- Changelog commit tables include a `Date` column with each commit's author time, taken from
  `git log --date=format:'%Y-%m-%d %H:%M %z'`.
- ADRs and module notes record `created` and `updated` in frontmatter as
  `YYYY-MM-DDTHH:MM±HH:MM`.

Every vault note uses the vault's frontmatter (`type`, `title`, `status`, `created`, `updated`,
`tags`). Vault updates go in their own `docs:` commits.
