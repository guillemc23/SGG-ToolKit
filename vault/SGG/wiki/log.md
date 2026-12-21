---
type: meta
title: Wiki Log
status: evergreen
created: 2026-12-19
updated: 2026-12-21T21:48+01:00
tags:
  - meta
  - log
---

# Wiki Log

Newest completed operations appear first.

Navigation: [[index|Wiki index]] · [[overview|Vault overview]] · [[hot|Recent context]]

## [2026-12-21 21:48 +0100] engineering | Phase 5 patch-level HOD-Net results

- Operation: `eng-phase-5-patch-results`, on branch `feat/phase-5-evaluation` (PR #9).
- The test-split patch run finished at 21:46. Patch-level mAP is 43.76 (pyramid 51.80,
  paper 55.9), so the paper did not score split patches.
- Offline merges of the two detection folders (scratch script, not committed): full
  resolution only 43.58; pyramid + full resolution **54.04**, with ship, boat, car, airplane
  and lattice tower within 0.25 points of the paper. The paper likely detected at full
  resolution everywhere. Recorded in [[Phase 5 Evaluation]] and [[STAR Benchmark Results]].
- Next: the direct test, the whole test split with `HODNetConfig(refine_classes=None)`.

## [2026-12-21 21:23 +0100] engineering | Phase 5 patch-level detection scoring

- Operation: `eng-phase-5-patches`, on branch `feat/phase-5-evaluation` (PR #9).
- Documented `dd1ca67`, `22dcfae`, `3b099d5` and `0fe5527`: HOD-Net scored on mmrotate's
  1024 / 200 px split patches, with per-patch ground truth at polygon IoF 0.7. New:
  [[eosgg.ops.polygon]]; updated [[eosgg.data.tiling]], [[eosgg.models.detectors]],
  [[eosgg.cli]], [[Module Notes]] and [[Phase 5 Evaluation]].
- The test-split patch run stopped at 211 of 264 images in a reboot; resumed at 20:57.
  The patch mAP will be recorded when the run finishes.

## [2026-12-21 11:31 +0100] engineering | Phase 5 test-split results: SGCls, HBB PredCls, HOD-Net mAP

- Operation: `eng-phase-5-results`, on branch `feat/phase-5-evaluation` (PR #9).
- OBB SGCls and HBB PredCls finished overnight; HMR@1500 = 37.81 and 48.25 (paper 37.89 and
  48.33), every metric within 0.12 points. Recorded in [[Phase 5 Evaluation]] and
  [[STAR Benchmark Results]]; README results table in `0e04ff0`.
- OBB HOD-Net: a reboot stopped the run at 253 of 264 images; `--skip-existing` finished it.
  mAP 51.80 vs the paper's 55.9. The ground truth matches the official test annotations
  (43,828 objects) and no image is capped. On 33 test images, adding full-resolution windows
  to the legacy half-resolution pyramid raises mAP from 56.44 to 58.99 (airplanes and
  boarding bridges, not cars): resolution explains part of the gap. Patch-level scoring is
  still untested.

## [2026-12-21 02:23 +0100] engineering | Phase 5 implemented: STAR evaluation metrics

- Operation: `eng-phase-5-done`, on branch `feat/phase-5-evaluation` (started 01:41 from
  `gui-dev` at `c068d78`, after PRs #5, #6 and #7 were merged).
- Added [[eosgg.evaluation]] (scene graph MR@K / mMR@K / HMR@K and detection mAP), `eosgg sgg
  evaluate`, `eosgg detector evaluate`, `sgg predict --split`, `--skip-existing` on both
  `predict` commands, and `eosgg.data.star.ground_truth_boxes`. New: [[Phase 5 Evaluation]],
  [[ADR-0012 Evaluation scope and legacy metric definitions]]; updated [[eosgg.cli]],
  [[eosgg.data.star]], [[Package Architecture]], [[Legacy Environment and MMCV Parity]] and
  [[Module Notes]].
- Parity: the metrics match the legacy `evaluate_relation_of_one_image` (exact) and
  `eval_rbbox_map` / `eval_map` (1e-6) on synthetic fixtures. OBB RPCM PredCls on the test
  split: MR / mMR / HMR @1500 = 64.00 / 41.17 / 50.11 (paper 64.23 / 41.24 / 50.23).
- Finding: MMCV 1.6's `box_iou_rotated` fails on exactly same-shape boxes with collinear
  edges (0.31 for 0.90).

## [2026-12-20 19:03 +0100] engineering | Phase 4c PR #7 opened; CI tolerance fix

- Opened PR #7 (`feat/phase-4c-hbb` into `feat/phase-4b-sgdet-hbb`, stacked on #6 and #5).
- CI found a CPU-dependent float32 rounding difference (3e-5) in the HBB box coder parity
  test; tolerance widened in `2f89c74`, recorded in [[Phase 4c HBB]].

## [2026-12-20 18:59 +0100] engineering | Phase 4c implemented: horizontal-box checkpoints

- Operation: `eng-phase-4c-done`, on branch `feat/phase-4c-hbb` (started 17:34 from
  `feat/phase-4b-sgdet-hbb` at `c4f1ef1`; PRs #5 and #6 still open).
- Added the HBB HOD-Net (Faster R-CNN branches, `HBB_HODNET`) to [[eosgg.models.detectors]],
  `batched_nms_offset` / `batched_nms_exact` to [[eosgg.ops.hbb]], HBB geometry, PPG
  features, selection, class NMS and label matching to [[eosgg.models.relation]], HBB
  checkpoints to [[eosgg.models.convert]], [[eosgg.models.sgg]] and [[eosgg.cli]]. New:
  [[Phase 4c HBB]], [[ADR-0011 Horizontal-box port and legacy quirks]]; updated
  [[eosgg.data.tiling]], [[Legacy Environment and MMCV Parity]] and [[Package Architecture]].
- Parity with the published HBB weights: HOD-Net 169/169 detections on 0701 and 346/347 on
  0717; PredCls / SGCls on 0701 with the same 10,000 pairs, labels and predicates (scores
  within 7.3e-6); SGDet on 0717 with exact selection, the same ground-truth-matched PPG
  labels and pairs, and identical predicates.
- Fix: sliding windows are now column-major like the legacy split (`5efd5f4`); the row order
  changed which tiles the HBB HOD-Net refines.

## [2026-12-20 16:04 +0100] engineering | Phase 4b implemented: SGDet with the whole HOD-Net

- Operation: `eng-phase-4b-done`, on branch `feat/phase-4b-sgdet-hbb` (started 15:03 from
  `feat/phase-4-relation` at `d1eaa10`, PR #5 still open).
- Added `objects` (detection selection, greedy class NMS) and SGDet to
  [[eosgg.models.relation]], SGDet to [[eosgg.models.sgg]] (both HOD-Net branches), input
  padding to [[eosgg.models.detectors]] and `--task sgdet` to [[eosgg.cli]]. New:
  [[Phase 4b SGDet]], [[ADR-0010 SGDet port and legacy tie behaviour]]; updated
  [[Legacy Environment and MMCV Parity]], [[Package Architecture]], [[Phase 4 Relation]] and
  [[ADR-0009 Relation head port and legacy-exact preprocessing]].
- Parity with `LOBB_RPCM_SGDet.pth` on test image 0701: the same 206 detections in the same
  order on CPU (one near-tie swap on GPU), the same 42,230 pairs, relation outputs within
  2.1e-5 except around duplicated detections, whose ties are rounding noise in legacy too.
- Findings: the SGDet script disables pair pruning; converted checkpoints are smaller because
  the published ones carry 0.96 GB of optimizer state and unused modules; `torch.cdist` is not
  exact at image coordinates. HBB checkpoints move to Phase 4c.

## [2026-12-20 14:56 +0100] engineering | Phase 4 implemented: PPG pair pruning and RPCM relation head

- Operation: `eng-phase-4-done`, on branch `feat/phase-4-relation` (started 14:02 from
  `gui-dev` at `202053a`, after PR #4 was merged).
- Added [[eosgg.ops.raster]] (bit-exact `cv2.fillPoly`), [[eosgg.ops.resize]] (bit-exact
  `cv2.resize` bilinear when shrinking), [[eosgg.models.relation]] (geometry, semantic filter,
  PPG, RPCM, `RelationHead`), [[eosgg.models.sgg]] (whole-image PredCls / SGCls, RPCM
  checkpoint loading, `eosgg-sgg-v1` files) and `eosgg sgg convert` / `predict` in
  [[eosgg.cli]]. Extended [[eosgg.ops.obb]], [[eosgg.models.detectors]] and
  [[eosgg.models.convert]]. Decision: [[ADR-0009 Relation head port and legacy-exact preprocessing]].
- Parity: pairs, semantic filter, PPG order and layout masks are exact on real data. With the
  published weights on test image 0701 the predicate and object labels agree 100 % with the
  legacy toolkit and probabilities within 7.2e-6, in both tasks. About 3 s per image on GPU.
- Findings: the legacy SGCls filters read ground-truth labels; `SF_list.json` equals the
  train-split matrix (145 pairs); the PPG weights equal `best_model_OBB.pth`; a
  `Tensor.bool()` aliasing bug in the semantic filter was fixed (`ceddd6c`).
- Details: [[Phase 4 Relation]], [[Legacy Environment and MMCV Parity]].

## [2026-12-20 13:58 +0100] engineering | Phase 3 implemented: HOD-Net detector in plain PyTorch

- Operation: `eng-phase-3-done`, on branch `feat/phase-3-detector`, rebased at 13:57 onto
  `gui-dev` after the CI merge (PR #3).
- Added [[eosgg.models.backbones]] (Swin-L on torchvision blocks), [[eosgg.models.necks]]
  (FPN), [[eosgg.models.detectors]] (oriented RPN, RoI head, Oriented R-CNN, HOD-Net
  multi-scale inference), [[eosgg.models.convert]] (mmrotate checkpoints), and the
  `eosgg detector convert` / `predict` commands in [[eosgg.cli]]. Decision:
  [[ADR-0008 Detector port and checkpoint conversion]].
- Parity: the tiny random parts match mmdet / mmrotate exactly in order. Whole test image
  0717 with the real weights gives the same 856 detections as the legacy `simple_test`, with
  scores within 1.5e-5. That holds both in the test and through the CLI on the converted
  checkpoint. 18 s per image on the GPU (11 s with `--tf32`), against 4 min for legacy on CPU.
- Fixed two [[eosgg.ops.rotated]] bugs found by the port (near-duplicate and zero-area
  boxes). MMCV has the first one too.
- Recorded the detector fixtures in [[Legacy Environment and MMCV Parity]] and the status of
  the [[Reference oriented-det]] findings. Training is deferred. Details: [[Phase 3 Detector]].

## [2026-12-20 03:28 +0100] engineering | CI fix: pin setup-uv release

- Operation: `eng-ci-fix`, on branch `dev/github-actions-ci`.
- The first CI run failed to resolve `astral-sh/setup-uv@v10` (no floating major tag). Pinned
  `v10.4.2` in `573fb70` (03:25). The second run passed both jobs (checks in 1m29s). See
  [[Project Rules]].

## [2026-12-20 03:22 +0100] engineering | GitHub Actions CI

- Operation: `eng-ci`, on branch `dev/github-actions-ci` (from `gui-dev`).
- Added a CI workflow: ruff, mypy and pytest on the locked environment for every pull request,
  plus a check that every commit message in the PR follows the convention. See
  [[Project Rules]].

## [2026-12-20 03:20 +0100] engineering | Phase 3 started: oriented detector

- Operation: `eng-phase-3-start`, on branch `feat/phase-3-detector` (from `gui-dev`).
- Read the HOD-Net config, checkpoint (two Oriented R-CNN branches, 534 M parameters) and the
  legacy multi-scale `simple_test`; mapped the [[Reference oriented-det]] findings to it.

## [2026-12-20 03:09 +0100] engineering | Phase 2 implemented: torchgeo-compatible STAR data

- Operation: `eng-phase-2-done`, on branch `feat/phase-2-data` (stacked on Phase 1).
- Added [[eosgg.data.star_annotations]] (VG JSONs → HDF5 cache), [[eosgg.data.tiling]],
  [[eosgg.data.star]] (`STAR`, `STARTiles`: torchgeo `NonGeoDataset`), [[eosgg.data.transforms]],
  [[eosgg.data.collate]], the [[eosgg.cli]] `eosgg data` commands, and `poly2obb_min_area` in
  [[eosgg.ops.obb]].
- 185 tests pass. On real data: 219,120 objects and 400,848 relations; 70k/33k/24k tiles;
  only 83.3% of val relations fit inside a 1024 px tile. Details: [[Phase 2 Data]].

## [2026-12-20 02:51 +0100] engineering | Phase 2 started: torchgeo-compatible STAR data

- Operation: `eng-phase-2-start`, on branch `feat/phase-2-data` (stacked on Phase 1, PR #1).
- Audited the dataset at `/mnt/d/star`: the legacy h5 is lossy (fixed 1/3 scale), and the legacy
  val split leaks 11 test images. Decided on the VG JSONs, the folder split and min-area OBBs:
  [[ADR-0007 STAR annotation source and split]]. Plan: [[Phase 2 Data]].

## [2026-12-20 02:45 +0100] engineering | Phase 1: MMCV parity, GPU checks, oriented-det lessons

- Operation: `eng-phase-1-parity`, on branch `feat/phase-1-structures-ops`.
- Recreated the legacy environment (`.venv-legacy`: Python 3.10, torch 1.12.1, mmcv-full 1.6.0)
  and dumped a parity fixture. All ops match MMCV / mmrotate: IoU within 1.8e-7, NMS identical,
  RoI align within 6.1e-6, transforms and flips exact. See [[Legacy Environment and MMCV Parity]].
- Found that MMCV's `nms_rotated(labels=...)` ignores labels, and that mmrotate's core
  `bbox_flip` hardcodes `oc` (the training flip is `RRandomFlip`).
- CUDA gives the same results as CPU; IoU 3000×3000 takes 5 ms on GPU.
- Read DL4EO's oriented-det and mapped its MMRotate-migration fixes to phases:
  [[Reference oriented-det]]. [[ADR-0003 Python 3.12 modern stack]] updated for Python 3.13.

## [2026-12-20 02:11 +0100] engineering | Phase 1 implemented: structures and ops

- Operation: `eng-phase-1-done`, on branch `feat/phase-1-structures-ops` (not merged).
- Added 5 modules, each with a note: [[eosgg.ops.obb]], [[eosgg.ops.hbb]],
  [[eosgg.ops.rotated]], [[eosgg.ops.roi_align_rotated]] and [[eosgg.structures.box_list]].
  Added the decision [[ADR-0006 Box coordinate and angle conventions]].
- 98 tests pass. Rotated IoU matches shapely to within 1e-9, and rotated RoI align matches
  torchvision at angle 0. Details and commit times are in [[Phase 1 Structures and ops]].

## [2026-12-20 02:02 +0100] engineering | Phase 1 started: structures and ops

- Operation: `eng-phase-1-start`, on branch `feat/phase-1-structures-ops` (from `gui-dev` at
  `1595f0e`).
- Recorded the plan, conventions and verification strategy in
  [[Phase 1 Structures and ops]].

## [2026-12-20 02:00 +0100] engineering | License, Typer rule and vault timestamps

- Operation: `eng-phase-0-followups`, on branch `gui-dev`.
- Added the Apache-2.0 `LICENSE` (`ce62f1d`). Added the rules that every CLI uses Typer
  ([[ADR-0005 Typer for command-line interfaces]]) and that every vault entry carries a date and
  time. Ported `scripts/check_commit_msg.py` to Typer (`d9f7f5a`).
- Backfilled times on earlier entries from git author times: the Phase 0 log entry, the
  changelog commit table, and the engineering notes' frontmatter.
- Updated [[Project Rules]], [[Phase 0 Rules and restructure]], the index and the hot cache.

## [2026-12-20 01:46 +0100] engineering | Phase 0: rules, tooling and restructure

- Operation: `eng-phase-0`. Started the `eosgg` package and moved the upstream toolkit to
  `legacy/`. See [[Phase 0 Rules and restructure]].
- Created 8 pages: [[Project Rules]], [[Package Architecture]], [[Module Notes]],
  ADR-0001 to ADR-0004 and the Phase 0 changelog. Updated the index, the overview and the hot
  cache.
- The vault is now tracked in git. PDFs and `inbox/` stay local, and `.raw/` and `.obsidian/`
  are excluded from the whitespace hooks so the content hashes stay intact.

## [2026-12-19] ingest | STAR paper figures (second pass)

- Operation: `ingest-star-figures-1`. Source: the existing paper capture `src-e47970a529ca4cd13a20`, now rendered with
  poppler 26.12.
- Read all 11 figures and completed Secs. 5.4 and 5.5.1. Updated 8 pages (the paper
  source, STAR Dataset, the task page, CAC Framework, HOD-Net, PPG Network, RPCM and
  STAR Source Discrepancies), plus the log and the hot cache.
- Added 2 claims: the class distribution (accepted) and RPCM's qualitative behaviour
  (provisional).

## [2026-12-19] ingest | STAR paper, project page, SGG-ToolKit docs

- Operation: `ingest-star-sgg-toolkit-1` (after capture `capture-sgg-star-1`).
- Sources: 6 captures (the arXiv 2406.09410v3 PDF, the project page HTML, and README,
  INSTALL, DATASET and METRICS).
- Created 13 pages: 3 sources, 8 concepts, 1 entity and 1 question. Recorded 6 sources
  and 16 claims, of which 13 are accepted and 3 contested.
- Partial extraction: the PDF text was extracted without figures, and the `fi`/`fl`
  ligatures were lost.
