# eosgg

**Scene graph generation for Earth Observation imagery, in plain PyTorch.**

`eosgg` detects objects (horizontal or oriented boxes) in large satellite images, prunes
candidate object pairs and predicts the relationships between them, producing a scene graph of
`<subject, relationship, object>` triplets. It targets the
[STAR](https://linlin-dev.github.io/project/STAR.html) benchmark first.

> **Status: evaluation (Phase 5).** Box structures, pure-PyTorch rotated ops (verified
> against MMCV), torchgeo-compatible STAR datasets, both HOD-Net detectors (oriented and
> horizontal boxes) and the RPCM relation model in all three settings reproduce the upstream
> toolkit from its published weights, and the STAR metrics (MR@K, mMR@K, HMR@K and detection
> mAP) reproduce its evaluation code. The remaining models are being ported from the upstream
> toolkit in `legacy/` one module at a time, without MMCV, MMDetection, MMRotate, apex or custom
> CUDA extensions.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+.

```bash
git clone <this-repo> && cd SGG-ToolKit
uv sync
uv run python -c "import eosgg; print(eosgg.__version__)"
```

## Data

See [DATASET.md](DATASET.md) for downloading STAR. The metrics are described in
[METRICS.md](METRICS.md). Once the image release is extracted and `STAR_SGG_Annotation.zip`
is downloaded:

```bash
# 1. Annotation cache (about 10 s): official split, min-area oriented boxes, relations
uv run eosgg data prepare-annotations /path/to/STAR_SGG_Annotation.zip /path/to/STAR \
    --output data/processed/star_sgg.h5
# 2. Optional but recommended: 1024 px tile images for training
uv run eosgg data prepare-tiles /path/to/STAR data/processed/star_sgg.h5 data/processed/tiles \
    --split train --skip-empty --workers 8
```

`/path/to/STAR` is the folder that contains `STAR-object`. The datasets are torchgeo
`NonGeoDataset`s:

```python
from pathlib import Path
from torch.utils.data import DataLoader
from eosgg.data.collate import collate_sgg
from eosgg.data.star import STARTiles

ds = STARTiles(
    Path("/path/to/STAR"),
    Path("data/processed/star_sgg.h5"),
    split="train",
    skip_empty=True,
    tile_dir=Path("data/processed/tiles"),
)
batch = next(iter(DataLoader(ds, batch_size=4, collate_fn=collate_sgg)))
# batch["image"]: (4, 3, 1024, 1024); batch["bbox_xywha"], batch["label"], batch["relation"]: lists
```

## Object detection

The STAR toolkit's HOD-Net detector (Swin-L with Oriented R-CNN for oriented boxes, or with
Faster R-CNN for horizontal boxes; two branches over an image pyramid) runs from its published
checkpoints (`OBB_swin_L_OBD.pth`, `HBB_swin_L_OBD.pth`), either directly or after a one-off
conversion:

```bash
# Convert once (about 30 s): both branches, classes in the eosgg vocabulary order
uv run eosgg detector convert /path/to/OBB_swin_L_OBD.pth checkpoints/hodnet_obb_swin_l.pt \
    --annotations data/processed/star_sgg.h5
# Detect: one <image stem>.pt per image with le90 boxes, scores, labels and class logits
uv run eosgg detector predict checkpoints/hodnet_obb_swin_l.pt /path/to/image.png \
    --output outputs/detections
```

A 3764×3448 image takes about 18 s on a recent GPU (11 s with `--tf32`, which is slightly less
exact). The horizontal-box checkpoint converts and runs the same way; its detections files hold
`(N, 4)` `x1, y1, x2, y2` boxes plus `boxes_per_class`, and its tiling settings are chosen from
the checkpoint. From Python:

```python
from pathlib import Path

from eosgg.models.convert import load_hodnet

model = load_hodnet(Path("checkpoints/hodnet_obb_swin_l.pt")).cuda()
det = model.detect(image)  # image: (3, H, W) RGB, 0-255; det.boxes: (N, 5) le90, labels from 1
# A horizontal-box checkpoint gives det.boxes (N, 4) x1, y1, x2, y2 and det.boxes_per_class
```

## Scene graph generation

The STAR toolkit's RPCM relation model runs from its published checkpoints, oriented
(`LOBB_RPCM_*.pth`) or horizontal (`LHBB_RPCM_*.pth`), in three settings: **PredCls** (ground-truth boxes and labels), **SGCls** (ground-truth boxes,
predicted labels) and **SGDet** (boxes and labels from the whole HOD-Net detector). PredCls and
SGCls prune the pairs with PPG; oriented SGDet, as in the toolkit's own script, scores every
pair, while horizontal SGDet prunes them too.

```bash
# Convert once per task (about 20 s): detector, pair pruning and relation head in one file
uv run eosgg sgg convert /path/to/LOBB_RPCM_PredCls.pth checkpoints/rpcm_predcls.pt \
    --annotations data/processed/star_sgg.h5 --task predcls
# Predict: one <image stem>.pt per image with pairs, predicates and triplet scores
uv run eosgg sgg predict checkpoints/rpcm_predcls.pt /path/to/STAR --image 0701.png \
    --annotations data/processed/star_sgg.h5 --output outputs/scene_graphs
```

`predict` prints the top triplets (for example `crane over dock`). A PredCls or SGCls image takes
about 3 s on a recent GPU. Image resizing, pair pruning and layout masks reproduce the legacy
toolkit bit-for-bit, so the predicted predicates match it.

For SGDet, convert `LOBB_RPCM_SGDet.pth` with `--task sgdet` (about 20 s, 3.1 GB: it keeps both
HOD-Net branches) and call `predict` the same way; no annotations are read for the objects. An
image with 200 detections (40,000 pairs) takes about 20 s; one with 500 detections (275,000
pairs) takes about 3 minutes and more GPU memory than a 24 GB card has.

Horizontal-box checkpoints work with the same commands; their boxes are `(N, 4)`
`x1, y1, x2, y2`, and ground-truth boxes are the envelopes of the annotated polygons. The
toolkit's horizontal SGDet prunes pairs with labels matched to the ground truth (IoU 0.5), which
`predict` reproduces by default (`--no-gt-filter` uses the predicted labels instead). Because it
keeps at most 10,000 pairs, horizontal SGDet stays fast on dense images: 0717 (223 detections,
49,506 candidate pairs) takes about 20 s.

From Python:

```python
from pathlib import Path

from eosgg.models.sgg import load_sgg

model, classes, predicates = load_sgg(Path("checkpoints/rpcm_predcls.pt"))
graph = model.cuda()(image, boxes, labels)  # boxes: (N, 5) le90 in image pixels, labels from 1
graph.pairs, graph.predicates, graph.triple_scores  # (P, 2), (P,), (P,), best triplet first

model, classes, predicates = load_sgg(Path("checkpoints/rpcm_sgdet.pt"))
graph = model.cuda()(image)  # SGDet: graph.boxes, graph.labels, graph.scores are the detections
```

## Evaluation

The STAR metrics score saved predictions. `predict` writes one file per image (`--split` runs
a whole split, `--skip-existing` resumes an interrupted run) and `evaluate` scores a folder:

```bash
# Scene graphs: MR@K, mMR@K and HMR@K at K = 1000, 1500, 2000
uv run eosgg sgg predict checkpoints/rpcm_predcls.pt /path/to/STAR \
    --annotations data/processed/star_sgg.h5 --split test --output outputs/eval/obb_predcls \
    --skip-existing --top 0
uv run eosgg sgg evaluate outputs/eval/obb_predcls --annotations data/processed/star_sgg.h5 \
    --split test --output outputs/eval/obb_predcls.json
# Detection: per-class AP and mAP (PASCAL VOC 2007, IoU 0.5)
uv run eosgg detector predict checkpoints/hodnet_obb_swin_l.pt /path/to/STAR/STAR-object/test/*/*.png \
    --output outputs/eval/obb_detector --skip-existing
uv run eosgg detector evaluate outputs/eval/obb_detector --annotations data/processed/star_sgg.h5 \
    --split test
```

A relation is recalled at K when one of the K best triplets has its subject class, predicate
and object class, and boxes overlapping both of its boxes with IoU 0.5. MR@K divides the
recalled relations by the image's distinct pairs (STAR pairs can carry several predicates),
mMR@K averages the recall of each predicate, and HMR@K is their harmonic mean. These
definitions, and the legacy evaluation's quirks (skipped images, absent predicates counting
0), follow the upstream code; `--pixel-offset 1` reproduces its `x2 - x1 + 1` box widths.
From Python, `eosgg.evaluation.SceneGraphEvaluator` and `DetectionEvaluator` take plain tensors.

On the STAR test split (264 images) the published weights reproduce the paper; the small
differences come from the ground truth, which eosgg reads at full precision where the paper
used the toolkit's rounded `.h5` file:

| Model, K = 1500 / 2000 | MR@K | mMR@K | HMR@K |
| --- | --- | --- | --- |
| OBB RPCM PredCls, eosgg | 64.00 / 65.64 | 41.17 / 42.18 | 50.11 / 51.36 |
| OBB RPCM PredCls, paper | 64.23 / 65.86 | 41.24 / 42.30 | 50.23 / 51.51 |
| OBB RPCM SGCls, eosgg | 51.19 / 52.60 | 29.97 / 30.78 | 37.81 / 38.84 |
| OBB RPCM SGCls, paper | 51.29 / 52.72 | 30.04 / 30.85 | 37.89 / 38.92 |
| HBB RPCM PredCls, eosgg | 64.17 / 65.61 | 38.66 / 39.61 | 48.25 / 49.40 |
| HBB RPCM PredCls, paper | 64.27 / 65.67 | 38.73 / 39.70 | 48.33 / 49.48 |

The OBB HOD-Net (Swin-L) reaches 51.80 mAP (VOC 2007, IoU 0.5) on whole test images, against
the paper's 55.9. The ground truth is the same 43,828 objects as the official test
annotations; the gap is in the inference. Like the legacy toolkit, HOD-Net starts its pyramid
at half resolution on large images and looks at full resolution only around ships. On 33 test
images, adding full-resolution windows raises the mAP from 56.4 to 59.0 (airplanes and
boarding bridges gain most, cars do not), so resolution explains part of the gap but not all
of it.

Predicting the test split takes about 25–33 minutes for PredCls or SGCls on a 24 GB laptop
GPU (most of it reading the largest images) and about 2 hours 15 minutes for HOD-Net
detection; scoring takes seconds.

## Development

Read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing. In short:

```bash
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
uv run ruff format && uv run ruff check --fix && uv run mypy && uv run pytest
```

Commits follow `<type>: <description>` (`feat`, `fix`, `tweak`, `refactor`, `perf`, `docs`,
`test`, `dev`, `chore`). Design notes, decision records and changelogs live in the Obsidian
vault under `vault/SGG/`.

## Roadmap

1. Box structures and pure-PyTorch rotated ops (IoU, NMS, RoIAlignRotated)
2. STAR dataset, transforms and large-image patching
3. Oriented detector (Swin-L + Oriented R-CNN), with a converter for the published checkpoints
4. Pair pruning (PPG) and relationship heads (RPCM done for PredCls, SGCls and SGDet on oriented
   and horizontal boxes; Motifs, IMP, GPS-Net, ...)
5. SGG evaluation (MR@K, mMR@K, HMR@K) and detection mAP, checked against the paper
6. Training engine (`torch.amp`, `torchrun` DDP, configs); `legacy/` is then removed

## Acknowledgements

This project builds on the official STAR implementation,
[SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit) (Apache-2.0), which accompanies:

> Li et al., *STAR: A First-Ever Dataset and a Large-Scale Benchmark for Scene Graph Generation
> in Large-Size Satellite Imagery*, IEEE TPAMI 2025. [arXiv:2406.09410](https://arxiv.org/abs/2406.09410)

The upstream README is kept at [legacy/README.md](legacy/README.md).
