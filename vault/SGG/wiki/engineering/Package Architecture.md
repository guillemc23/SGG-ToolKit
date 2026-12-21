---
type: engineering
title: "Package Architecture"
status: developing
created: 2026-12-20T01:46+01:00
updated: 2026-12-21T02:23+01:00
tags:
  - engineering
  - architecture
related:
  - "[[Phase 5 Evaluation]]"
  - "[[Phase 4c HBB]]"
  - "[[Phase 4 Relation]]"
  - "[[CAC Framework]]"
  - "[[HOD-Net]]"
  - "[[PPG Network]]"
  - "[[RPCM]]"
  - "[[Project Rules]]"
---

# Package Architecture

`eosgg` reimplements the [[CAC Framework]] (detection, then pair pruning, then relationship
prediction) as a plain-PyTorch package with a `src/` layout. The upstream code stays in
`legacy/` as a read-only reference until every module is ported
([[ADR-0001 Fresh src package with legacy reference]]).

## Subpackages

| Subpackage | Responsibility | Main legacy source |
| --- | --- | --- |
| `eosgg.structures` | `BoxList` container for HBB `(x1, y1, x2, y2)` and OBB `(cx, cy, w, h, θ)` boxes | `maskrcnn_benchmark/structures/` |
| `eosgg.ops` | IoU, NMS and RoI align for HBB (torchvision) and OBB (pure torch) | `maskrcnn_benchmark/layers/`, `mmcv.ops` |
| `eosgg.data` | STAR dataset, transforms, large-image patch split and merge | `data/datasets/visual_genome.py`, `img_split_bridge_tools*.py` |
| `eosgg.models.detectors` | Swin-L + FPN + Oriented R-CNN or Faster R-CNN ([[HOD-Net]], OBB and HBB) and a checkpoint converter | `modeling/detector/two_stage_RS_*.py`, `mmrote_RS/` |
| `eosgg.models.relation` | [[PPG Network]] pair pruning, [[RPCM]], Motifs, IMP, GPS-Net, ... | `modeling/roi_heads/relation_head/` |
| `eosgg.engine` | Training and inference loops (`torch.amp`, `torchrun` DDP) | `engine/`, `tools/relation_train_net.py` |
| `eosgg.evaluation` | Detection mAP (VOC 2007), SGG MR@K / mMR@K / HMR@K ([[STAR Evaluation Metrics]]) | `data/datasets/evaluation/vg/`, mmrotate `core/evaluation/eval_map.py` |
| `eosgg.cli` | Command-line entry points | `tools/`, `Scripts/` |

## Data flow

```mermaid
flowchart LR
    img["Large satellite image"] --> patch["eosgg.data<br/>patch split"]
    patch --> det["eosgg.models.detectors<br/>Swin-L + Oriented / Faster R-CNN"]
    det --> merge["merge + rotated or horizontal NMS<br/>eosgg.ops"]
    merge --> boxes["BoxList (OBB/HBB)<br/>eosgg.structures"]
    boxes --> sf["eosgg.models.relation<br/>semantic class-pair filter"]
    sf --> ppg["PPG pair pruning<br/>(above 10,000 pairs)"]
    ppg --> rel["Relation head<br/>(RPCM, Motifs, ...)"]
    det -. "FPN + RoI head features<br/>(eosgg.models.sgg)" .-> rel
    rel --> sg["Scene graph<br/>triplets"]
    sg --> eval["eosgg.evaluation<br/>MR@K, mMR@K, HMR@K"]
    merge -. "detections" .-> map["eosgg.evaluation<br/>mAP"]
```

## Port status

| Subpackage | Status |
| --- | --- |
| `eosgg.structures` | Phase 1 done: [[eosgg.structures.box_list]] |
| `eosgg.ops` | Phase 1 done: [[eosgg.ops.obb]], [[eosgg.ops.hbb]], [[eosgg.ops.rotated]], [[eosgg.ops.roi_align_rotated]] |
| `eosgg.data` | Phase 2 done (PR #2): [[eosgg.data.star_annotations]], [[eosgg.data.tiling]], [[eosgg.data.star]] (torchgeo `NonGeoDataset`), [[eosgg.data.transforms]], [[eosgg.data.collate]] |
| `eosgg.models.*` (detector) | Phase 3 done, inference only (PR #4): [[eosgg.models.backbones]], [[eosgg.models.necks]], [[eosgg.models.detectors]], [[eosgg.models.convert]]. HBB HOD-Net: [[Phase 4c HBB]]. Training comes with the engine |
| `eosgg.models.relation` | Phase 4 done for OBB PredCls / SGCls (PR #5): [[eosgg.models.relation]], [[eosgg.models.sgg]], with [[eosgg.ops.raster]] and [[eosgg.ops.resize]]. OBB SGDet: [[Phase 4b SGDet]] (PR #6). HBB PredCls / SGCls / SGDet: [[Phase 4c HBB]] (PR #7); other heads later |
| `eosgg.cli` | [[eosgg.cli]]: `eosgg data prepare-annotations`, `prepare-tiles` (Phase 2), `eosgg detector convert`, `predict` (Phase 3), `eosgg sgg convert`, `predict` (Phase 4; SGDet in Phase 4b; HBB checkpoints in Phase 4c), `eosgg sgg evaluate`, `eosgg detector evaluate`, `predict --split` (Phase 5) |
| `eosgg.evaluation` | Phase 5 (branch `feat/phase-5-evaluation`): [[eosgg.evaluation]], scene graph metrics and detection mAP ([[Phase 5 Evaluation]]) |
| `eosgg.engine` | Phase 6 (planned): training loop, `torch.amp`, DDP, configs ([[ADR-0012 Evaluation scope and legacy metric definitions]]) |

## Conventions

- Oriented boxes use `(cx, cy, w, h, angle)`, with the angle in radians and the **le90**
  convention. This matches `version='le90'` in `legacy/configs/RSOBB/STAR_obb_*.py`, which
  the published checkpoints were trained with.
- Tensor shapes are documented in every docstring (see [[Project Rules]]).
- Full rationale: [[ADR-0006 Box coordinate and angle conventions]].
