# eosgg

**Scene graph generation for Earth Observation imagery, in plain PyTorch.**

`eosgg` detects objects (horizontal or oriented boxes) in large satellite images, prunes
candidate object pairs and predicts the relationships between them, producing a scene graph of
`<subject, relationship, object>` triplets. It targets the
[STAR](https://linlin-dev.github.io/project/STAR.html) benchmark first.

> **Status: oriented detector (Phase 3).** Box structures, pure-PyTorch rotated ops (verified
> against MMCV), torchgeo-compatible STAR datasets and HOD-Net inference (which reproduces the
> upstream detections from the published weights) are in place. The remaining models are being
> ported from the upstream toolkit in `legacy/` one module at a time, without MMCV, MMDetection,
> MMRotate, apex or custom CUDA extensions.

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

The STAR toolkit's HOD-Net detector (Swin-L + Oriented R-CNN, two branches over an image
pyramid) runs from its published mmrotate checkpoint, either directly or after a one-off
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
exact). From Python:

```python
from pathlib import Path

from eosgg.models.convert import load_hodnet

model = load_hodnet(Path("checkpoints/hodnet_obb_swin_l.pt")).cuda()
det = model.detect(image)  # image: (3, H, W) RGB, 0-255; det.boxes: (N, 5) le90, labels from 1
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
4. Pair pruning (PPG) and relationship heads (RPCM, Motifs, ...)
5. Training engine and SGG evaluation; `legacy/` is then removed

## Acknowledgements

This project builds on the official STAR implementation,
[SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit) (Apache-2.0), which accompanies:

> Li et al., *STAR: A First-Ever Dataset and a Large-Scale Benchmark for Scene Graph Generation
> in Large-Size Satellite Imagery*, IEEE TPAMI 2025. [arXiv:2406.09410](https://arxiv.org/abs/2406.09410)

The upstream README is kept at [legacy/README.md](legacy/README.md).
