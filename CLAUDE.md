# eosgg: project instructions

`eosgg` is a scene graph generation package for Earth Observation imagery, starting with the STAR
dataset. It is written in plain PyTorch. The full rules are in [CONTRIBUTING.md](CONTRIBUTING.md);
the ones most often broken are repeated here.

## Hard rules

- **uv only.** Use `uv add` / `uv add --dev` / `uv remove` and `uv run <cmd>`. Never use `pip install`.
- **No OpenMMLab or compiled extensions.** Never import `mmcv`, `mmdet`, `mmrotate` or `apex`, and
  never add C++/CUDA builds. Use `torch` / `torchvision`. Only `scripts/legacy/` may import
  `mmcv`, to dump parity fixtures from `.venv-legacy`.
- **Type everything.** Every function and method, private ones included, annotates all of its
  parameters and its return type (`-> None` too).
- **Docstring everything.** Every module, class, function and method gets a Google-style docstring
  with `Args:` / `Returns:` / `Raises:`. Tensor arguments and returns need their shape and box format.
- **CLIs use Typer**: an explicit `typer.Typer()` app with `Annotated` arguments and options.
  Never use `argparse` or `typer.run`.
- **`legacy/` is read-only reference.** Port code out of it into `src/eosgg/`. Never import from it.
- **Update the Obsidian vault** (`vault/SGG/wiki/engineering/`, plus `log.md`, `index.md` and
  `hot.md`) for every change, in a separate `docs:` commit.
  Every vault entry carries its date **and time** (`date '+%Y-%m-%d %H:%M %z'`).

## Before every commit

```bash
uv run ruff format && uv run ruff check --fix && uv run mypy && uv run pytest
```

## Commits

Commits are atomic. The header format is `<type>: <description>`: imperative, lowercase, no
trailing period, at most 72 characters.
Types: `feat`, `fix`, `tweak`, `refactor`, `perf`, `docs`, `test`, `dev`, `chore`.
