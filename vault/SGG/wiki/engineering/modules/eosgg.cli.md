---
type: module
title: "eosgg.cli"
status: stable
created: 2026-12-20T03:05+01:00
updated: 2026-12-20T03:12+01:00
tags:
  - engineering
  - module
  - cli
  - typer
related:
  - "[[ADR-0005 Typer for command-line interfaces]]"
  - "[[eosgg.data.star]]"
  - "[[Phase 2 Data]]"
---

# `eosgg.cli`

**Files:** `src/eosgg/cli/main.py`, `src/eosgg/cli/data.py` · **Added:** `ecc7a79` (2026-12-20
03:02 +0100) · **Tests:** `tests/cli/test_data_cli.py`

The `eosgg` console script (`[project.scripts] eosgg = "eosgg.cli.main:app"`), a Typer app
([[ADR-0005 Typer for command-line interfaces]]). Typer moved from the dev group to the runtime
dependencies (`0b34797`).

## Commands

```bash
uv run eosgg version
uv run eosgg data prepare-annotations /mnt/d/star/STAR_SGG_Annotation.zip /mnt/d/star/STAR/STAR \
    --output data/processed/star_sgg.h5            # 7.4 s on the full dataset
uv run eosgg data prepare-tiles /mnt/d/star/STAR/STAR data/processed/star_sgg.h5 \
    data/processed/tiles --split train --size 1024 --gap 200
```

`prepare-annotations` has `--keep-duplicates` and `--keep-self-relations`. `prepare-tiles` takes
repeated `--split`, `--size`, `--gap`, `--img-rate-thr`, `--skip-empty`, `--workers`,
`--compress-level` and `--overwrite`. `data/processed/` is
git-ignored.
