---
type: module
title: "eosgg.cli"
status: stable
created: 2026-12-20T03:05+01:00
updated: 2026-12-21T21:23+01:00
tags:
  - engineering
  - module
  - cli
  - typer
related:
  - "[[Phase 5 Evaluation]]"
  - "[[eosgg.evaluation]]"
  - "[[Phase 4c HBB]]"
  - "[[eosgg.models.sgg]]"
  - "[[Phase 4 Relation]]"
  - "[[ADR-0005 Typer for command-line interfaces]]"
  - "[[eosgg.data.star]]"
  - "[[Phase 2 Data]]"
  - "[[Phase 3 Detector]]"
  - "[[eosgg.models.convert]]"
---

# `eosgg.cli`

**Files:** `src/eosgg/cli/main.py`, `src/eosgg/cli/data.py`, `src/eosgg/cli/detector.py`,
`src/eosgg/cli/sgg.py`, `src/eosgg/cli/common.py` · **Added:** `ecc7a79` (2026-12-20
03:02 +0100) · **Tests:** `tests/cli/test_data_cli.py`, `tests/cli/test_detector_cli.py`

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

## Detector commands (Phase 3, 2026-12-20 04:19 +0100, `f8fccfd`)

```bash
uv run eosgg detector convert /mnt/d/star/weights/OBB_swin_L_OBD.pth \
    checkpoints/hodnet_obb_swin_l.pt --annotations data/processed/star_sgg.h5   # 24 s, 2.14 GB
uv run eosgg detector predict checkpoints/hodnet_obb_swin_l.pt image1.png image2.png \
    --output outputs/detections --device cuda --score-thr 0.05 [--tf32]
```

- `convert` writes both HOD-Net branches in the eosgg format ([[eosgg.models.convert]]). With
  `--annotations`, the classifier follows that cache's class order, and conversion fails if the
  names differ.
- `predict` accepts eosgg or mmrotate checkpoints and writes `<output>/<stem>.pt` per image
  (`boxes` `(N, 5)` le90, `scores`, `labels` from 1, `class_logits` `(N, C + 1)` background
  first, `classes`).
- `--tf32` (added 2026-12-20 13:54 +0100, `880f1a5`) allows TF32 for convolutions and
  matmuls. It is off by default because it shifts scores by about 1e-3 and can add or drop
  detections at the score threshold. The command restores the previous setting when it ends.

## Scene graph commands (Phase 4, 2026-12-20 14:50 +0100, `3c46293`)

```bash
uv run eosgg sgg convert /mnt/d/star/weights/LOBB_RPCM_PredCls.pth checkpoints/rpcm_predcls.pt \
    --annotations data/processed/star_sgg.h5 --task predcls                     # 16 s, 2.0 GB
uv run eosgg sgg predict checkpoints/rpcm_predcls.pt /mnt/d/star/STAR/STAR \
    --annotations data/processed/star_sgg.h5 --image 0701.png --image 0717.png \
    --output outputs/scene_graphs [--device cuda] [--no-gt-filter] [--min-side 2] [--top 5] [--tf32]
```

- `convert` checks the checkpoint's class names against the annotation cache, derives the
  allowed class pairs from its train split and writes the `eosgg-sgg-v1` format
  ([[eosgg.models.sgg]]). `--task` (`predcls` or `sgcls`) must be the task the checkpoint was trained for; the
  file does not record it, so it is not checked, and it sets the number of graph steps.
- `predict` reads each named image's ground-truth boxes (and labels) from the cache, runs the
  model and writes `<output>/<stem>.pt` with the `SceneGraph` fields plus `objects` (indices
  of the kept annotations), `classes` and `predicate_names`; it prints the `--top` triplets.
  `--gt-filter` (default) lets the SGCls pair filters read the ground-truth classes, as the
  legacy evaluation does ([[ADR-0009 Relation head port and legacy-exact preprocessing]]).
  `--min-side 2` drops boxes the legacy DOTA loader drops (default 0, keep all). TF32 is off
  unless `--tf32`, and the previous setting is restored.
- Tested in CI with a tiny mmrotate-layout checkpoint (`tests/cli/test_sgg_cli.py`).

### SGDet (Phase 4b, 2026-12-20 15:19 +0100, `b78fb9e`)

```bash
uv run eosgg sgg convert /mnt/d/star/weights/LOBB_RPCM_SGDet.pth checkpoints/rpcm_sgdet.pt \
    --annotations data/processed/star_sgg.h5 --task sgdet                       # 22 s, 3.1 GB
uv run eosgg sgg predict checkpoints/rpcm_sgdet.pt /mnt/d/star/STAR/STAR \
    --annotations data/processed/star_sgg.h5 --image 0701.png --image 0717.png  # 0701: ~20 s
```

- `predict` on an SGDet checkpoint ignores the annotations' boxes: it prints
  `N detections, P pairs`, writes `objects` as `-1` per detection (no annotation behind them)
  and the detections as `boxes`, `labels`, `scores`. `--gt-filter` and `--min-side` have no
  effect. On 0701: 206 detections, 42,230 pairs; on 0717: 525 detections, 275,100 pairs, about
  200 s (16:00 +0100, see [[Phase 4b SGDet]]).

## Horizontal boxes (Phase 4c, 2026-12-20 18:37 +0100, `5079b8a`, `a91feb4`)

- `eosgg detector convert` / `predict` take `HBB_swin_L_OBD.pth`; `predict` writes `(N, 4)`
  boxes and `boxes_per_class` `(N, C + 1, 4)` for horizontal checkpoints, and the tiling
  follows the box type.
- `eosgg sgg convert` takes `LHBB_RPCM_*.pth` and prints the box type. `eosgg sgg predict`
  gives horizontal models the envelopes of the annotated polygons as ground truth;
  `--gt-filter` (default on) also passes them to horizontal SGDet, whose PPG then reads
  ground-truth-matched labels like the legacy evaluation. `--min-side` measures the shorter
  side of either box type.

## Evaluation (Phase 5, 2026-12-21 01:50-01:58 +0100, `8dbaf43`, `66a905e`, `222ffca`, `15ee1b8`)

```bash
# Scene graphs of a whole split (resumable), then the STAR metrics
uv run eosgg sgg predict checkpoints/rpcm_predcls.pt /mnt/d/star/STAR/STAR \
    --annotations data/processed/star_sgg.h5 --split test --output outputs/eval/obb_predcls \
    --skip-existing --top 0
uv run eosgg sgg evaluate outputs/eval/obb_predcls --annotations data/processed/star_sgg.h5 \
    --split test --output outputs/eval/obb_predcls.json
# Detections of the test images, then the per-class AP and mAP
uv run eosgg detector predict checkpoints/hodnet_obb_swin_l.pt <test images> \
    --output outputs/eval/obb_detector --skip-existing
uv run eosgg detector evaluate outputs/eval/obb_detector --annotations data/processed/star_sgg.h5 \
    --split test
```

- `sgg predict` takes `--split` (every image of the split, after any `--image`; one of the two
  is required) and `--skip-existing`; `detector predict` takes `--skip-existing`.
- `sgg evaluate` prints MR, mMR and HMR at each K (`--k`, repeatable, default 1000, 1500,
  2000) and the number of evaluated and skipped images. Options: `--iou-threshold`,
  `--pixel-offset` (1 = legacy horizontal widths), `--per-predicate` (recall of each
  predicate at the largest K), `--output` (JSON).
- `detector evaluate` prints a per-class table (ground truths, detections, recall, AP) and
  the mAP. Options: `--iou-threshold`, `--mode 11points|area`, `--pixel-offset`, `--output`.
- Both evaluate commands rebuild the ground truth in the predictions' box type
  (`eosgg.data.star.ground_truth_boxes`) and, with `--split`, refuse a folder that does not
  cover the split exactly. The file lookup is shared in `eosgg.cli.common`
  (`annotated_predictions`). See [[eosgg.evaluation]].

## Patch-level detection scoring (Phase 5, 2026-12-21 12:08 +0100, `0fe5527`)

```bash
uv run eosgg detector predict checkpoints/hodnet_obb_swin_l.pt <test images> \
    --output outputs/eval/obb_detector_patches --patches --skip-existing
uv run eosgg detector evaluate outputs/eval/obb_detector_patches \
    --annotations data/processed/star_sgg.h5 --split test
```

- `predict --patches` (with `--patch-size 1024`, `--patch-gap 200`) calls
  `HODNet.detect_patches` ([[eosgg.models.detectors]]). The file keeps the boxes in image
  pixels and adds `patches` `(K, 4)` (windows `x1, y1, x2, y2`) and `patch_index` `(N,)`.
- `evaluate` recognises such files and scores them **patch by patch**: each patch is one
  evaluator update, against the objects assigned to it by `window_objects`
  ([[eosgg.data.tiling]], [[eosgg.ops.polygon]]) with `--iof-threshold` (default 0.7, as
  mmrotate's split). An object in several patches counts once per patch, as in mmrotate's
  split test set. The summary counts patches (`N patches`, `from M images`), and the JSON
  records `patches` and `iof_threshold`. A folder that mixes whole-image and patch files is
  refused.
- Test: `test_evaluate_patches` (`tests/cli/test_detector_cli.py`).
