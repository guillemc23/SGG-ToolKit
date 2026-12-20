---
address: c-000011
type: source
title: "SGG-ToolKit Repository Docs"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - source
  - documentation
  - code
source_type: documentation
author: "SGG-ToolKit maintainers"
date_published: 2025-04-18
url: "https://github.com/Zhuzi24/SGG-ToolKit"
source_id: "src-9a7982bc07ba5587dfdb, src-9f46982b74aededc13bf, src-70601fd4c59bdae2f8a1, src-81f9294cd2a68c508cf2"
sha256: "see Captures table"
authority: official
independence_key: "STAR authors (Li et al., Wuhan University)"
review_state: active
key_claims:
  - "The tested environment is Python 3.8 with torch 1.7.1+cu110, mmcv-full 1.7.1 and mmdet 2.26.0."
  - "HBB-type SGG requires replacing the installed mmdet package with the repo's lib_mmdet/mmdet."
  - "Released relationship-prediction weights cover RPCM only; baseline weight links are empty."
related:
  - "[[SGG-ToolKit]]"
  - "[[STAR Benchmark Results]]"
---

# SGG-ToolKit Repository Docs

These are the four top-level Markdown docs of the local SGG-ToolKit checkout, staged
into `inbox/` and captured byte-for-byte. The README says it was "Last Updated on 2025-04-18".

## Captures

| Doc | Capture (`.raw/captured/`) | Bytes |
|---|---|---|
| README.md | `9d977e3ca48e7ee8cdb7b55fa9c0909539fa34f3707de173d312fda92138e374.md` | 12,091 |
| INSTALL.md | `a3886db2319fb89689cfd91e15ff5da3a2749838c4c736ab7deb22e4fe13d721.md` | 3,650 |
| DATASET.md | `3bb01e43dbbb6971e779e39b0e17ca7fe070ee435868fb7e14804b999e2d623c.md` | 958 |
| METRICS.md | `12956200fdb94041a2908f9f0e2d0ae6ee21ce5f0de02630f3c1b995182a2154.md` | 9,128 |

## README.md

- This is the official implementation of the TPAMI 2025 STAR paper.
- **Release history:**
  - 2024-06-14: paper on arXiv.
  - 2024-08-05: object detection data and evaluation released.
  - 2024-10-20: relationship prediction data and evaluation released.
  - 2025-04-18: toolkit code and the full SGG annotations released.
- People who only need detection are pointed to
  [STAR-MMRotate](https://github.com/yangxue0827/STAR-MMRotate) and
  [STAR-MMDetection](https://github.com/Zhuzi24/STAR-MMDetection).
- Pretrained HOD-Net detectors (Swin-L) for OBB and HBB, plus the GloVe file, come from
  [Hugging Face: Zhuzi24/STAR_OBJ_REL_WEIGHTS](https://huggingface.co/Zhuzi24/STAR_OBJ_REL_WEIGHTS).
  Detector weights go in `Pretrained_Obj/`. GloVe is extracted into the repo root.
- In the weights table, only the **RPCM** PredCls/SGCls/SGDet links point anywhere.
  The IMP, Motif, GPS-Net, SHA, HETSGG and PE-Net links are empty (`()`), as is the
  `Scripts` link.
- The code builds on Scene-Graph-Benchmark.pytorch, MMDetection and MMRotate.

## INSTALL.md

The setup steps are summarized in [[SGG-ToolKit#Installation]]. The doc warns that
results drift slightly unless library versions match `SGG_ToolKit_environment.yml`
exactly. It also lists two known errors:

- An MMCV version assertion. Fix: use `mmcv==1.6.0`.
- A stale `mmrotate.egg-link`. Fix: delete `mmrotate.egg-info`.

## DATASET.md

It describes merging the TRAIN/VAL/TEST images into a single `STAR_img` folder (1,273
images) and placing the annotation files next to it. See [[SGG-ToolKit#Dataset setup]].

## METRICS.md

It holds the OBD and SGG baseline tables, which match the paper's Tables 2 and 4. They
are summarized in [[STAR Benchmark Results]].
