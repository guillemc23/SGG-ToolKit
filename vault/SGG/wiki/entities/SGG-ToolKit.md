---
address: c-000009
type: entity
title: "SGG-ToolKit"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - entity
  - software
  - toolkit
entity_type: software
role: "Official codebase for STAR OBD and SGG experiments"
first_mentioned: "[[STAR Paper arXiv 2406.09410v3]]"
related:
  - "[[STAR Dataset]]"
  - "[[CAC Framework]]"
  - "[[STAR Benchmark Results]]"
sources:
  - "[[SGG-ToolKit Repository Docs]]"
  - "[[STAR Paper arXiv 2406.09410v3]]"
  - "[[STAR Project Page]]"
claim_ids:
  - clm-toolkit-method-count
  - clm-toolkit-install-env
  - clm-toolkit-dataset-layout
---

# SGG-ToolKit

The official open-source toolkit for the STAR paper:
[github.com/Zhuzi24/SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit), Apache-2.0
badge. It brings SGG for natural images and for satellite imagery together in one
codebase. It combines a `maskrcnn_benchmark`-style SGG code base (from
Scene-Graph-Benchmark.pytorch) with modified copies of MMRotate (`mmrote_RS/`) and
MMDetection (`mmdetection_RS/`, `lib_mmdet/`).

## Scope

- The paper and README say "about 30 OBD methods and 10 SGG methods". The README's
  weights table names 7 relationship predictors: IMP, Motif, GPS-Net, SHA, HETSGG,
  PE-Net and RPCM. The project page's introduction says "five". See
  [[STAR Source Discrepancies]].
- People who only need detection can use the separate
  [STAR-MMRotate](https://github.com/yangxue0827/STAR-MMRotate) and
  [STAR-MMDetection](https://github.com/Zhuzi24/STAR-MMDetection) repos.

## Installation

Based on INSTALL.md. The pinned reference environment is `SGG_ToolKit_environment.yml`.

1. `conda create -n SGG_ToolKit python=3.8`, then install ipython, scipy, h5py, ninja,
   yacs, cython, matplotlib, tqdm, opencv-python, overrides, shapely and ipdb.
2. `pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 torchaudio==0.7.2`. The
   docs say pip worked better than conda here.
3. Build **cocoapi** (`PythonAPI`) and **apex** (plain `python setup.py install`, without
   `--cuda_ext`) from the zips on the Hugging Face weights repo.
4. `pip install torch-geometric==2.0.4 torch-scatter==2.0.7 torch-sparse==0.6.9 numpy==1.23.5`.
5. Run `python setup.py build develop` in the repo root.
6. In `mmrote_RS/`, install openmim, then run `mim install mmcv-full==1.7.1`,
   `mim install mmdet==2.26.0`, `pip install -r requirements/build.txt` and
   `pip install -v -e .`.
7. **HBB SGG only:** replace the environment's `site-packages/mmdet` with the repo's
   `lib_mmdet/mmdet`.

The docs list two known errors:

- **MMCV version assertion:** use `mim install mmcv==1.6.0`.
- **mmrotate egg-link mismatch:** delete `mmrotate.egg-info`.

## Dataset setup

```text
STAR_SGG/
├── STAR_img/                       # all 1,273 images (TRAIN+VAL+TEST merged)
├── STAR-SGG-with-attri.h5
├── ...
└── STAR-SGG-dicts-with-attri.json
```

Point line 10 of `maskrcnn_benchmark/config/paths_catalog.py` at `yourpath/STAR_SGG/`.
The images and annotations come from
[Hugging Face: Zhuzi24/STAR](https://huggingface.co/datasets/Zhuzi24/STAR).

## Running

- **Prerequisites:**
  - Put the HOD-Net Swin-L detector weights in `Pretrained_Obj/`
    (`HBB_swin_L_OBD.pth` or `OBB_swin_L_OBD.pth`).
  - Extract the GloVe file into the repo root.
  - Both come from [Hugging Face: Zhuzi24/STAR_OBJ_REL_WEIGHTS](https://huggingface.co/Zhuzi24/STAR_OBJ_REL_WEIGHTS).
- **Entry point:** `tools/relation_train_net.py`, called with:
  - `--config-file configs/e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml`
  - `--mm_config configs/RSOBB/STAR_obb_predcls_sgcls.py`
  - `--mm_weight Pretrained_Obj/…`
- **Key options:**
  - `MODEL.ROI_RELATION_HEAD.USE_GT_BOX` / `USE_GT_OBJECT_LABEL` choose between
    PredCls, SGCls and SGDet.
  - `MODEL.ROI_RELATION_HEAD.PREDICTOR RPCM` picks the model.
  - `Type "Large_RS_OBB"` or `"Large_RS_HBB"` picks the box type.
  - `filter_method "PPG"` turns on [[PPG Network]] pair pruning.
- **Test or validation only:** pass the trained weights to `--mm_weight` and add
  `Only_test True test_outpath "$path"` or `Only_val True val_outpath "$path"`.
- **Released relationship weights:** only RPCM, for PredCls, SGCls and SGDet. The
  README's links for the other predictors are empty.
