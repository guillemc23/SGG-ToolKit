# eosgg

**Scene graph generation for Earth Observation imagery, in plain PyTorch.**

`eosgg` detects objects (horizontal or oriented boxes) in large satellite images, prunes
candidate object pairs and predicts the relationships between them, producing a scene graph of
`<subject, relationship, object>` triplets. It targets the
[STAR](https://linlin-dev.github.io/project/STAR.html) benchmark first.

> **Status: RPCM scene graphs (Phase 4).** Box structures, pure-PyTorch rotated ops (verified
> against MMCV), torchgeo-compatible STAR datasets, both HOD-Net detectors (oriented and
> horizontal boxes) and the RPCM relation model in all three settings reproduce the upstream
> toolkit from its published weights. The remaining models are being ported from the upstream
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
5. Training engine and SGG evaluation; `legacy/` is then removed

## Acknowledgements

This project builds on the official STAR implementation,
[SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit) (Apache-2.0), which accompanies:

> Li et al., *STAR: A First-Ever Dataset and a Large-Scale Benchmark for Scene Graph Generation
> in Large-Size Satellite Imagery*, IEEE TPAMI 2025. [arXiv:2406.09410](https://arxiv.org/abs/2406.09410)

The upstream README is kept at [legacy/README.md](legacy/README.md).
