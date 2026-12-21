---
type: meta
title: Wiki Index
status: evergreen
created: 2026-12-19
updated: 2026-12-21T02:23+01:00
tags:
  - meta
  - index
---

# Wiki Index

This catalog is updated by completed knowledge operations.

Start with [[overview|Vault overview]]. See [[hot|Recent context]] and
[[log|Operation history]] for completed work.

## Sources

- [[wiki/sources/STAR Paper arXiv 2406.09410v3|STAR Paper arXiv 2406.09410v3]]: the TPAMI 2025 STAR paper (arXiv v3)
- [[wiki/sources/STAR Project Page|STAR Project Page]]: official project page, with download and evaluation links
- [[wiki/sources/SGG-ToolKit Repository Docs|SGG-ToolKit Repository Docs]]: README, INSTALL, DATASET and METRICS docs

## Concepts

- [[wiki/concepts/SGG in Large-Size Satellite Imagery|SGG in Large-Size Satellite Imagery]]: the task and how it differs from natural-image SGG
- [[wiki/concepts/STAR Dataset|STAR Dataset]]: 219K objects, 400K triplets, 48 object and 58 relationship classes
- [[wiki/concepts/CAC Framework|CAC Framework]]: the three-stage cascade of HOD-Net, PPG and RPCM
  - [[wiki/concepts/HOD-Net|HOD-Net]]: holistic multi-class oriented detection
  - [[wiki/concepts/PPG Network|PPG Network]]: positive-only pair pruning via adversarial reconstruction
  - [[wiki/concepts/RPCM|RPCM]]: context-aware relationship prediction with prototypes
- [[wiki/concepts/STAR Evaluation Metrics|STAR Evaluation Metrics]]: mAP, and MR@K / mMR@K / HMR@K at K=1500/2000
- [[wiki/concepts/STAR Benchmark Results|STAR Benchmark Results]]: OBD and SGG baseline highlights

## Entities

- [[wiki/entities/SGG-ToolKit|SGG-ToolKit]]: the codebase, covering installation, dataset layout and running commands

## Engineering

- [[wiki/engineering/Project Rules|Project Rules]]: uv, ruff, full typing and docstrings, commit convention
- [[wiki/engineering/Package Architecture|Package Architecture]]: `eosgg` subpackages and data flow
- [[wiki/engineering/Legacy Environment and MMCV Parity|Legacy Environment and MMCV Parity]]: `.venv-legacy`, fixtures and parity results vs MMCV 1.6.0
- [[wiki/engineering/Reference oriented-det|Reference oriented-det]]: lessons from DL4EO's MMRotate-free detector, by phase
- [[wiki/engineering/modules/Module Notes|Module Notes]]: per-module notes for ported code
  - [[wiki/engineering/modules/eosgg.ops.obb|eosgg.ops.obb]], [[wiki/engineering/modules/eosgg.ops.hbb|eosgg.ops.hbb]], [[wiki/engineering/modules/eosgg.ops.rotated|eosgg.ops.rotated]], [[wiki/engineering/modules/eosgg.ops.roi_align_rotated|eosgg.ops.roi_align_rotated]], [[wiki/engineering/modules/eosgg.structures.box_list|eosgg.structures.box_list]]
  - [[wiki/engineering/modules/eosgg.data.star_annotations|eosgg.data.star_annotations]], [[wiki/engineering/modules/eosgg.data.tiling|eosgg.data.tiling]], [[wiki/engineering/modules/eosgg.data.star|eosgg.data.star]], [[wiki/engineering/modules/eosgg.data.transforms|eosgg.data.transforms]], [[wiki/engineering/modules/eosgg.data.collate|eosgg.data.collate]], [[wiki/engineering/modules/eosgg.cli|eosgg.cli]]
  - [[wiki/engineering/modules/eosgg.models.backbones|eosgg.models.backbones]], [[wiki/engineering/modules/eosgg.models.necks|eosgg.models.necks]], [[wiki/engineering/modules/eosgg.models.detectors|eosgg.models.detectors]], [[wiki/engineering/modules/eosgg.models.convert|eosgg.models.convert]]
  - [[wiki/engineering/modules/eosgg.ops.raster|eosgg.ops.raster]], [[wiki/engineering/modules/eosgg.ops.resize|eosgg.ops.resize]], [[wiki/engineering/modules/eosgg.models.relation|eosgg.models.relation]], [[wiki/engineering/modules/eosgg.models.sgg|eosgg.models.sgg]]
  - [[wiki/engineering/modules/eosgg.evaluation|eosgg.evaluation]], [[wiki/engineering/modules/eosgg.ops.polygon|eosgg.ops.polygon]]
- Decisions
  - [[wiki/engineering/decisions/ADR-0001 Fresh src package with legacy reference|ADR-0001]]: fresh `src/eosgg` package, with upstream in `legacy/`
  - [[wiki/engineering/decisions/ADR-0002 Plain PyTorch without OpenMMLab|ADR-0002]]: no MMCV/MMRotate/apex; pure-PyTorch ops and detector
  - [[wiki/engineering/decisions/ADR-0003 Python 3.12 modern stack|ADR-0003]]: Python 3.12, current torch and numpy 2
  - [[wiki/engineering/decisions/ADR-0004 Commit convention and tooling|ADR-0004]]: typed commits, ruff, mypy, pre-commit
  - [[wiki/engineering/decisions/ADR-0005 Typer for command-line interfaces|ADR-0005]]: Typer for every CLI
  - [[wiki/engineering/decisions/ADR-0006 Box coordinate and angle conventions|ADR-0006]]: continuous coordinates, le90 OBBs, rotation sense
  - [[wiki/engineering/decisions/ADR-0007 STAR annotation source and split|ADR-0007]]: VG JSONs as source, official folder split, min-area OBBs
  - [[wiki/engineering/decisions/ADR-0008 Detector port and checkpoint conversion|ADR-0008]]: torchvision-based HOD-Net port, mmrotate checkpoint conversion, background-first labels
  - [[wiki/engineering/decisions/ADR-0009 Relation head port and legacy-exact preprocessing|ADR-0009]]: RPCM + PPG port, bit-exact OpenCV resize and fillPoly, explicit SGCls ground-truth filter
  - [[wiki/engineering/decisions/ADR-0010 SGDet port and legacy tie behaviour|ADR-0010]]: SGDet without pair pruning, exact detection selection and class NMS, duplicate-detection ties, converted file sizes, the OpenCV choice
  - [[wiki/engineering/decisions/ADR-0011 Horizontal-box port and legacy quirks|ADR-0011]]: lib_mmdet as the HBB reference, box type switched by tensor width, legacy `+1` and NMS quirks kept, ground-truth-matched HBB SGDet labels opt-in in Python and default in the CLI, polygon-envelope ground truth
  - [[wiki/engineering/decisions/ADR-0012 Evaluation scope and legacy metric definitions|ADR-0012]]: Phase 5 is evaluation only (training is Phase 6), legacy metric definitions and quirks kept, continuous IoU by default, VOC 2007 detection mAP
- Changelogs
  - [[wiki/engineering/changes/Phase 0 Rules and restructure|Phase 0]]: rules, tooling, restructure (2026-12-20)
  - [[wiki/engineering/changes/Phase 1 Structures and ops|Phase 1]]: box structures and pure-PyTorch ops (implemented 2026-12-20 02:11, MMCV parity 02:45, branch `feat/phase-1-structures-ops`)
  - [[wiki/engineering/changes/Phase 2 Data|Phase 2]]: torchgeo-compatible STAR data pipeline (started 2026-12-20 02:51, implemented 03:08, branch `feat/phase-2-data`)
  - [[wiki/engineering/changes/Phase 3 Detector|Phase 3]]: HOD-Net inference in plain PyTorch, checkpoint converter, legacy parity (started 2026-12-20 03:20, implemented 04:19, CLI-checked 13:54, merged in PR #4)
  - [[wiki/engineering/changes/Phase 4 Relation|Phase 4]]: PPG pair pruning and RPCM for OBB PredCls / SGCls, legacy parity with the published weights (started 2026-12-20 14:02, implemented 14:50, PR #5)
  - [[wiki/engineering/changes/Phase 4b SGDet|Phase 4b]]: OBB SGDet with the whole HOD-Net, legacy parity with the published SGDet weights (started 2026-12-20 15:03, implemented 16:02, PR #6)
  - [[wiki/engineering/changes/Phase 4c HBB|Phase 4c]]: horizontal-box HOD-Net and RPCM (PredCls, SGCls, SGDet), legacy parity with the published HBB weights (started 2026-12-20 17:34, implemented 18:59, PR #7)
  - [[wiki/engineering/changes/Phase 5 Evaluation|Phase 5]]: STAR metrics (MR@K, mMR@K, HMR@K, detection mAP) matching the legacy code, test-split results vs the paper: scene graphs within 0.23 points, HOD-Net 51.80 vs 55.9 mAP (started 2026-12-21 01:41, implemented 02:23, results 11:31, branch `feat/phase-5-evaluation`)

## Questions

- [[wiki/questions/STAR Source Discrepancies|STAR Source Discrepancies]]: where the paper, project page and docs disagree
