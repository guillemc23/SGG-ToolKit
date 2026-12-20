---
address: c-000004
type: concept
title: "RPCM"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - concept
  - method
  - relationship-prediction
complexity: advanced
domain: "scene graph generation"
aliases:
  - Relationship prediction network with context-aware messaging
related:
  - "[[CAC Framework]]"
  - "[[PPG Network]]"
  - "[[STAR Benchmark Results]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
  - "[[SGG-ToolKit Repository Docs]]"
claim_ids:
  - clm-rpcm-sgcls-obb
  - clm-rpcm-pba-iterations
  - clm-rpcm-qualitative
---

# RPCM

The **relationship prediction network with context-aware messaging** is stage 3 of
the [[CAC Framework]]. It runs on the sparse graph produced by the [[PPG Network]].

## Components

### Progressive bi-context augmentation (PBA)

- **Messaging:** it uses graph-attention messaging on both nodes and edges.
  - Entities receive messages through three channels: entity→entity,
    relationship→subject and relationship→object.
  - Relationships receive messages through relationship→relationship,
    subject→relationship and object→relationship.
- **Progressive:** first-hop neighbours come first, then indirect context. The aim is
  to avoid noise from global context.
- **Global–local fusion:** keeps the discriminative local features of the triplet
  itself.
- It runs for **L iterations**, with L = 4 by default.
- Fig. 7 shows one PBA round, which has two halves:
  - **Progressive entity context augmentation:** messages flow along the Rel-Obj,
    Rel-Sub and Ent-Ent indexes, followed by global-local fusion of the entity
    features.
  - **Progressive relationship context augmentation:** messages flow along Obj-Rel,
    Sub-Rel and Rel-Rel, followed by fusion.

### Prototype-guided relationship learning

- **Prototypes:** class prototypes start from **GloVe** embeddings of the relationship
  labels. A learnable encoder then refines them, and both prototypes and predicted
  relationship features are mapped through two-layer MLPs into a shared space.
- **Losses**, summed without weights: `L = L_IC + L_ID + L_PC + L_PD`.
  - Instance-level: a cosine-similarity loss and a Euclidean margin loss.
  - Prototype-level: a compactness loss and a margin loss.
- **Inference:** predict the prototype with the highest cosine similarity.

GloVe vectors are why [[SGG-ToolKit]] needs the GloVe file.

## Results

- **OBB SGCls:** RPCM reaches HMR@1500/2000 = **37.89 / 38.92**, which is +5.17 / +4.76
  over the best baseline.
- **OBB SGDet:** +1.27 / +1.82 HMR.
- RPCM is the best method on mMR@K and HMR@K in every setting. It is **not** always the
  best on plain MR@K. For example, GPS-Net and SHA lead MR in PredCls. See
  [[STAR Benchmark Results]].

## Qualitative results

From Fig. 9 and Sec. 5.4. The scenes are an airport and a port, comparing HETSGG,
PE-Net and RPCM:

- **HETSGG** fails to distinguish `<ship, away from / approach, dock>`, which depends on
  the direction of the ship's wake.
- **PE-Net** predicts unreasonable triplets because it doesn't enforce contextual
  consistency. For example, it outputs `<airplane0, parking in the same apron with,
  airplane2>` even though airplane0 is parked on apron1 and airplane2 on apron2.
- **RPCM** gets these right. Its green edges (plausible but unannotated) show it also
  finds relationships that were never labelled.

## Ablations

| PBA iterations L | PredCls HMR@1500 |
|---|---|
| 1 | 48.43 |
| 2 | 49.35 |
| 3 | 49.79 |
| **4** | **50.23** |
| 5 | 48.61 |

The authors conclude that too much context hurts performance. Fig. 11 illustrates
this with lattice towers far apart in a power-line scene:

- At L = 1, pairs such as lattice_tower11–28 and 15–26 are predicted wrongly.
- These errors are fixed progressively as L rises to 4.
- Some errors come back at L = 5.

Removing parts of RPCM on PredCls gives the following HMR@1500 (Table 7):

| Configuration | HMR@1500 |
|---|---|
| No context augmentation | 46.27 |
| Object context augmentation (OCA) only | 47.87 |
| OCA + RCA with a linear classifier | 45.51 |
| Full model (OCA + RCA + prototype matching) | 50.23 |

RCA is relationship context augmentation. The linear-classifier variant has the
highest MR (66.55) but a low mMR, so prototype matching mainly helps the
long-tailed classes.
