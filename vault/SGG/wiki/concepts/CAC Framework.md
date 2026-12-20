---
address: c-000001
type: concept
title: "CAC Framework"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - concept
  - method
complexity: advanced
domain: "scene graph generation"
aliases:
  - Context-aware cascade cognition
related:
  - "[[HOD-Net]]"
  - "[[PPG Network]]"
  - "[[RPCM]]"
  - "[[SGG in Large-Size Satellite Imagery]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
claim_ids: []
---

# CAC Framework

The **context-aware cascade cognition (CAC)** framework is the STAR paper's proposed
pipeline for [[SGG in Large-Size Satellite Imagery]]. It runs three stages in
sequence:

```mermaid
flowchart LR
  I[Large-size VHR image] --> H[HOD-Net<br/>holistic multi-class OBD]
  H --> P[PPG<br/>pair proposal via adversarial reconstruction]
  P --> R[RPCM<br/>context-aware relationship prediction]
  R --> G[Scene graph]
```

| Stage | Module | Problem solved |
|---|---|---|
| 1 | [[HOD-Net]] | Detect objects of very different scales and aspect ratios without cropping or resizing damage |
| 2 | [[PPG Network]] | Prune N(N−1) candidate pairs to a top-k set that fits on one GPU, learning from positive pairs only |
| 3 | [[RPCM]] | Predict relationships using context from neighbouring entities and relationships, plus relationship prototypes |

## Architecture details

Fig. 6 of [[STAR Paper arXiv 2406.09410v3]] shows the full pipeline:

1. **Object detection:** the detector ([[HOD-Net]]) runs on the full large image.
2. **Entity embedding:** each detected object is turned into **semantic**, **spatial**
   and **visual** features.
3. **Pair proposal generation:** subject–object pair features from the full pair
   matrix go into the two adversarial encoder–decoders (PED1/PED2). These produce a
   score for each pair, and the top-scored proposal pairs form a sparse graph.
4. **Relationship prediction with context-aware messaging:** starting from the
   sparse graph, entity and relationship messaging indexes drive alternating
   rounds of entity messaging and fusion and relationship messaging and fusion
   (the PBA module). The result is a relationship representation.
5. **Prototype construction:** relationship labels (for example "away from",
   "approach", "parallelly docked at") are embedded and encoded into prototypes.
   Relationship representations are matched against them to output the scene graph.

## Training regime

- **Detectors:** AdamW, batch size 2, learning rate 1e-4, standard 1x (12-epoch)
  schedule, RTX 3090 GPUs.
- **SGG models:** trained with SGD on top of the **frozen** detector.
  - PredCls and SGCls: batch size 4, learning rate 1e-3.
  - SGDet: batch size 2, learning rate 1e-3, with per-class NMS at IoU 0.5.
- The paper credits PPG with making SGG possible "under common computational
  conditions (e.g., one single GPU)".

## In the codebase

In [[SGG-ToolKit]], the relationship predictor is chosen with
`MODEL.ROI_RELATION_HEAD.PREDICTOR` (for example `RPCM`) and pair filtering with
`filter_method "PPG"`. Both are run through `tools/relation_train_net.py`.
