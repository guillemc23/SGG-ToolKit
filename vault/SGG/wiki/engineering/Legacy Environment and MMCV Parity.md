---
type: engineering
title: "Legacy Environment and MMCV Parity"
status: evergreen
created: 2026-12-20T02:45+01:00
updated: 2026-12-21T02:23+01:00
tags:
  - engineering
  - testing
  - parity
  - phase-1
related:
  - "[[Phase 5 Evaluation]]"
  - "[[eosgg.evaluation]]"
  - "[[Phase 4c HBB]]"
  - "[[eosgg.ops.resize]]"
  - "[[eosgg.ops.raster]]"
  - "[[Phase 4 Relation]]"
  - "[[Phase 1 Structures and ops]]"
  - "[[Phase 3 Detector]]"
  - "[[ADR-0002 Plain PyTorch without OpenMMLab]]"
  - "[[ADR-0006 Box coordinate and angle conventions]]"
---

# Legacy environment and MMCV parity

**Recorded:** 2026-12-20 02:45 +0100

The pure-PyTorch ops in `eosgg.ops` are checked against real MMCV 1.6.0 and mmrotate outputs.
Those outputs come from a separate, throwaway environment, so eosgg never depends on MMCV.

## The legacy environment

`scripts/legacy/setup_env.sh` builds `.venv-legacy/`, which git ignores:

| Package | Version | Note |
| --- | --- | --- |
| Python | 3.10 | the newest version mmcv-full 1.6 wheels support |
| torch / torchvision | 1.12.1 / 0.13.1 (CPU) | from the PyTorch CPU index |
| mmcv-full | 1.6.0 | prebuilt wheel from the OpenMMLab `cpu/torch1.12` index |
| numpy | < 2 | mmcv 1.x is not numpy-2 compatible |

Fixes the script applies for WSL2 and a modern glibc:

- `patchelf --clear-execstack` on torch's shared libraries, which otherwise fail to load with
  "cannot enable executable stack".
- The mmcv extension declares `libssl.so.1.1` / `libcrypto.so.1.1` as NEEDED but uses no OpenSSL
  symbol. The script checks that with `nm` and refuses to continue if any is used, then drops
  the NEEDED entries.
- `setuptools<70`, because mmcv 1.6 imports `pkg_resources`.

Only `scripts/legacy/` may import `mmcv` (see [[Project Rules]]).

## The fixture

`scripts/legacy/dump_mmcv_fixtures.py` is a Typer CLI
([[ADR-0005 Typer for command-line interfaces]]) that generates deterministic inputs (seed 0).
It writes the inputs and MMCV's outputs to `tests/fixtures/mmcv_parity_v1.pt` (59 entries,
about 900 KB, under the 1 MB large-file hook):

- **Rotated IoU**: 200×170 boxes, 50 of them offset to about 20,000 px to stress float32.
  Pairwise IoU, IoF and aligned IoU.
- **Rotated NMS**: 400 boxes at thresholds 0.1, 0.3, 0.5 and 0.7, class-agnostic and per class.
- **RoIAlignRotated**: 5 configurations (aligned and unaligned, clockwise and counter-clockwise,
  sampling 1 and 2, outputs 7×7 and 5×3). Forward outputs and feature gradients.
- **le90 transforms**: mmrotate `obb2poly`, `poly2obb` (on exact and jittered quads),
  `obb2hbb`, `hbb2obb`, cv2-based `poly2obb_np`, and the training-pipeline flip.

`tests/ops/test_mmcv_parity.py` (23 tests) skips when the fixture is missing.

## Results (2026-12-20 02:45 +0100)

| Op | Max difference vs MMCV | Tolerance in test |
| --- | --- | --- |
| `box_iou_rotated` pairwise | 1.8e-7 | 1e-6 |
| `box_iou_rotated` IoF | 3.6e-7 | 1e-6 |
| `box_iou_rotated` aligned | 6.0e-8 | 1e-6 |
| `nms_rotated` | identical keep lists (4 thresholds) | exact |
| `batched_nms_rotated` | identical keep lists (4 thresholds) | exact |
| `roi_align_rotated` forward | 2.3e-6 to 6.1e-6 | 1e-5 |
| `roi_align_rotated` gradient | 2.4e-6 to 4.8e-6 | 1e-5 |
| `obb2poly`, `poly2obb`, `hbb2obb`, `obb2hbb` | 1e-13 or less | float64 default |
| `BoxList.flip` (h, v, diagonal) | exact after the +1 shift | float64 default |

Against a float64 reference, MMCV's float32 IoU is off by up to 1.6e-7 and ours by 1.2e-7. At
20,000 px both are off by 1.36e-7.

## Findings

- **MMCV's `labels=` argument does nothing.** In mmcv 1.6, `nms_rotated(..., labels=...)`
  appends the label column, but the CPU kernel never reads it, and the CUDA kernel's
  `multi_label` branch loads the boxes with a stride of 6 and then ignores the label. The legacy
  per-class NMS (mmrotate `multiclass_nms_rotated`) instead shifts each box centre by
  `label * (max_coordinate + 1)`, and the fixture records exactly that. eosgg's
  `batched_nms_rotated` matches it.
- **MMCV thresholds differ by device.** The CPU kernel suppresses when `IoU >= thr`, the CUDA
  kernel when `IoU > thr`. eosgg uses `>` on every device, as torchvision does.
- **mmrotate has two flips.** The core `bbox_flip` in `core/bbox/transforms.py` hardcodes
  `version = 'oc'`. Training uses `RRandomFlip.bbox_flip` in `datasets/pipelines/transforms.py`,
  which for le90 maps `θ → norm(π − θ)` and keeps θ for diagonal flips. That is the reference.
  The dump script extracts the method with `ast`, because importing the pipeline module would
  need mmdet.
- **Discrete vs continuous mirroring.** mmrotate flips with `W − x − 1`; eosgg uses `W − x`, by
  design ([[ADR-0006 Box coordinate and angle conventions]]). The test applies the shift.
- **mmrotate `obb2hbb` returns an OBB.** For le90 it returns the enclosing HBB as
  `(cx, cy, w, h, 0)`, or `(cx, cy, h, w, −π/2)` when the box is taller than wide. eosgg returns
  `xyxy`; the test compares through `hbb2obb`.
- **`poly2obb` and the cv2 `poly2obb_np` disagree on irregular quads.** The torch version uses
  the longest edge; the cv2 one uses `minAreaRect`. On jittered quads they differ by several
  pixels and up to about 1.6 rad. eosgg matches the torch version exactly. Which one the STAR
  annotation loader should use is open for Phase 2.

## GPU consistency (2026-12-20 02:45 +0100)

`tests/ops/test_cuda.py` checks that rotated IoU, NMS and RoI align give the same results on CUDA
as on CPU. Timings on an RTX PRO 5000 Blackwell (laptop) with torch 2.16 + cu132:

| Op | GPU | CPU (earlier) |
| --- | --- | --- |
| `box_iou_rotated` 3000×3000 | 0.005 s | 0.60 s |
| `nms_rotated` 3000 boxes | 0.006 s | 0.42 s |
| `roi_align_rotated` 1,024 RoIs, C=256, 7×7 | 0.018 s | 0.46 s |

## Detector fixtures (Phase 3, 2026-12-20 03:32–04:19 +0100)

`scripts/legacy/dump_detector_fixtures.py` (Typer) builds mmdet / mmrotate parts in the
legacy environment and records their outputs. Run it with
`PYTHONPATH=legacy/mmdetection_RS:legacy/mmrote_RS`. `setup_env.sh` now also installs what
mmdet and mmrotate import: scipy, terminaltables, six, pycocotools, matplotlib and e2cnn.

- **Stubs.** The legacy detector modules import `maskrcnn_benchmark` (compiled extensions)
  and `mmrotate.apis`. The script registers empty stand-ins for them, then loads
  `two_stage_RS_multi_12.py` by path.
- **mmdet quirks.** mmdet's Swin `train()` returns `None`, so `.eval()` cannot be chained.
  Head test configs must be `ConfigDict`s, because they are read as attributes.

| Command | Output | Contents |
| --- | --- | --- |
| `components` | `tests/fixtures/detector_parity_v1.pt` (1.0 MB, committed) | tiny random Swin, FPN, RPN and RoI head from the legacy config (embed 8, FPN 16, FC 32, 5 classes), both coders, anchors. fp16 weights; large tensors are stored as 2048 fixed samples |
| `checkpoint` | `data/processed/hodnet_branch_parity_v1.pt` (git-ignored) | branch 0 of the real checkpoint on a 512 px crop of test image 0717: FPN features, proposals, detections |
| `hodnet` | `data/processed/hodnet_parity_v1.pt` (git-ignored) | the legacy `simple_test` on the whole of image 0717 (3764×3448): 856 detections and their logits; 4 min on CPU |

Results are in [[Phase 3 Detector]] and [[eosgg.models.detectors]]. The two real-weight tests
(`tests/models/test_hodnet_checkpoint.py`) need `EOSGG_HODNET_WEIGHTS`, and the pyramid test
also needs `EOSGG_STAR_ROOT`. They skip in CI.

## Relation fixtures (Phase 4, 2026-12-20 14:29–14:44 +0100)

`scripts/legacy/dump_relation_fixtures.py` (Typer) runs the STAR toolkit's own
`ROIRelationHead.forward` for oriented boxes, with an mmrotate RoI head as the detector it
reads features from. Run it with `PYTHONPATH=legacy/mmdetection_RS:legacy/mmrote_RS`.
`setup_env.sh` now also installs yacs, scikit-learn, shapely, tqdm and h5py (14:29 +0100).

- **Partial import.** `maskrcnn_benchmark` cannot be imported whole (compiled extensions,
  every SGG model, GloVe files). Its packages are registered without running their
  `__init__`, the relation-head modules are loaded from their files, and only what the
  oriented PredCls / SGCls path never touches is stubbed; `RPCM` is rebuilt from its own
  source in `roi_relation_predictors.py`.
- **CPU only.** `.cuda()` calls are patched out and the checkpoint is loaded with
  `map_location="cpu"`.

| Command | Output | Contents |
| --- | --- | --- |
| `components` | `tests/fixtures/relation_parity_v1.pt` (0.95 MB, committed) | tiny widths, 60-pair PPG budget, random weights, 16 objects; PredCls and SGCls |
| `raster` | `tests/fixtures/raster_parity_v1.pt` (0.62 MB, committed) | `cv2.fillPoly` masks of 4,008 polygons, bit-packed |
| `resize` | `tests/fixtures/resize_parity_v1.pt` (0.18 MB, committed) | `cv2.resize` uint8 bilinear, shrinking and enlarging |
| `checkpoint` | `data/processed/rpcm_{predcls,sgcls}_parity_v1.pt` (about 45 MB each, git-ignored) | real RPCM weights and HOD-Net branch 0 on whole test image 0701 |

Results are in [[Phase 4 Relation]]. The real-weight tests
(`tests/models/test_sgg_checkpoint.py`) need `EOSGG_RPCM_WEIGHTS` and `EOSGG_STAR_ROOT` and
skip in CI.

## SGDet fixtures (Phase 4b, 2026-12-20 15:18–15:51 +0100)

Two more commands in `scripts/legacy/dump_relation_fixtures.py`:

| Command | Output | Contents |
| --- | --- | --- |
| `sgdet-components` | `tests/fixtures/sgdet_parity_v1.pt` (0.88 MB, committed) | detection selection (5 cases, through the legacy `batch()` with a fake detector), both class NMS passes (3 cases), a tiny SGDet head (20 detections, 210 pairs) |
| `sgdet-checkpoint` | `data/processed/rpcm_sgdet_parity_v1.pt` (100 MB, git-ignored) | the whole legacy SGDet pipeline of `LOBB_RPCM_SGDet.pth` on test image 0701: both HOD-Net branches, `batch()`, the relation head (about 5 min on CPU) |

Lessons from writing them (not toolkit bugs): round the tiny weights to half precision
*before* running the legacy head; mmdet's Swin `train()` returns `None`, so do not chain
`module.eval()`; import the mmrotate pipelines only after the legacy stubs are registered.
Results are in [[Phase 4b SGDet]]; the real-weight SGDet tests are in
`tests/models/test_sgg_checkpoint.py`.

## HBB fixtures (Phase 4c, 2026-12-20 17:52–2026-12-20 18:59 +0100)

The horizontal-box checkpoints run on `legacy/lib_mmdet`, the mmdet fork the toolkit installs
as `mmdet`, so the HBB dump scripts put it (and `legacy/mmrote_RS`) first on the path:
`PYTHONPATH=legacy/lib_mmdet:legacy/mmrote_RS .venv-legacy/bin/python ...`.

| Script, command | Output | Contents |
| --- | --- | --- |
| `dump_hbb_fixtures.py components` | `tests/fixtures/hbb_detector_parity_v1.pt` (committed) | tiny random RPN and RoI heads, the box coder, `multiclass_nms` on both sides of mmcv's 10,000-box split |
| `dump_hbb_fixtures.py checkpoint`, `hodnet` | `data/processed/hbb_branch_parity_v1.pt`, `hbb_hodnet_parity_v1.pt` (git-ignored) | one branch of `HBB_swin_L_OBD.pth` on a tile; the whole HOD-Net on test image 0701 |
| `dump_hbb_relation_fixtures.py components` | `tests/fixtures/hbb_relation_parity_v1.pt` (0.75 MB, committed) | HBB geometry, layout masks (bit-packed), PPG_HBB features and pair ranking, a tiny PredCls / SGCls head (60-pair budget) |
| `dump_hbb_relation_fixtures.py sgdet-components` | `tests/fixtures/hbb_sgdet_parity_v1.pt` (0.68 MB, committed) | HBB selection (5 cases, zero-area boxes), class NMS on per-class boxes (3 cases), a tiny SGDet head with ground-truth-matched PPG labels |
| `dump_hbb_relation_fixtures.py checkpoint --mode predcls\|sgcls` | `data/processed/hbb_rpcm_{predcls,sgcls}_parity_v1.pt` (32 MB each, git-ignored) | `LHBB_RPCM_*.pth` on test image 0701 (about 1 min on CPU each) |
| `dump_hbb_relation_fixtures.py sgdet-checkpoint` | `data/processed/hbb_rpcm_sgdet_parity_v1.pt` (git-ignored) | the whole legacy HBB SGDet pipeline on 0701, with the raw HOD-Net output |

Lessons from writing them (not toolkit bugs): the real-weight relation head needs 4096-d
object features; `maskrcnn_benchmark` is importable only after the legacy setup; classes
without detections come back as 1-d empty arrays. Results are in [[Phase 4c HBB]].

## Evaluation fixtures (Phase 5, 2026-12-21 01:45–01:58 +0100)

| Script, command | Output | Contents |
| --- | --- | --- |
| `dump_sgg_eval_fixtures.py metrics` | `tests/fixtures/sgg_eval_parity_v1.pt` (0.76 MB, committed) | the legacy `evaluate_relation_of_one_image` with `SGRecall` and `SGMeanRecall` on synthetic PredCls, SGCls and SGDet graphs (OBB and HBB, 7 images each, K = 5, 20, 100, 1000); only each pair's best predicate is stored |
| `dump_map_fixtures.py detection` | `tests/fixtures/map_parity_v1.pt` (72 KB, committed) | mmrotate's `eval_rbbox_map` (OBB) and mmdet's `eval_map` (HBB, with and without legacy coordinates) in 11-point and area AP, on 8 synthetic images and 6 classes |

Both run with the plain legacy interpreter (no `PYTHONPATH`): they register bare
`maskrcnn_benchmark`, `mmdet` and `mmrotate` packages and load only the metric files (the
package `__init__`s import the toolkit's detectors). `dump_map_fixtures.py` replaces the
process pools with a serial `starmap` and restores `np.bool` (removed in numpy 1.24) as
`bool`.

**Finding (2026-12-21 01:55 +0100):** MMCV 1.6's `box_iou_rotated` is wrong for boxes of
exactly the same width, height and angle whose long edges are collinear: 0.31 for a true
0.90, 0.18 for 0.43. On 2,000 random same-shape shifted pairs, 51 were off by more than 1e-3
(45 crossing 0.5); with sizes varied by 3 % or angles by 0.02 rad, none. Real detections and
ground truth never share an exact shape, so the published results are unaffected; the mAP
fixture varies the size of its shifted boxes by 1 %. Results are in [[eosgg.evaluation]].

## How to regenerate

```bash
bash scripts/legacy/setup_env.sh
.venv-legacy/bin/python scripts/legacy/dump_mmcv_fixtures.py
uv run pytest tests/ops/test_mmcv_parity.py
```
