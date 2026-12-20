---
address: c-000005
type: concept
title: "SGG in Large-Size Satellite Imagery"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - concept
  - task
  - scene-graph-generation
complexity: intermediate
domain: "computer vision, remote sensing"
aliases:
  - SGG in large-size VHR SAI
  - Remote sensing scene graph generation
related:
  - "[[STAR Dataset]]"
  - "[[CAC Framework]]"
  - "[[STAR Evaluation Metrics]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
claim_ids: []
---

# SGG in Large-Size Satellite Imagery

**Scene graph generation (SGG)** detects objects (nodes) and predicts directed
relationships between them (edges), producing triplets
`<subject, relationship, object>`. The STAR paper argues that, for satellite imagery
(SAI), this should be done **holistically on large, very-high-resolution images**
rather than on small crops.

## How it differs from SGG on natural images

| Natural-image SGG (e.g. VG-150) | Large-size VHR SAI |
|---|---|
| Small images, tens of objects | Up to ~31k px per side, thousands of objects |
| One label per pair | One-to-many labels per pair |
| Viewpoint-dependent predicates | Rotation-invariant ("absolute") relationships |
| Faster R-CNN with HBB is the norm | Arbitrary orientations, so OBB is needed |
| R@50/100 | K = 1,500/2,000 (see [[STAR Evaluation Metrics]]) |
| Most relationships are local | Many pairs are spatially disjoint and depend on context |

## Why context matters

Fig. 1 of [[STAR Paper arXiv 2406.09410v3]] uses a port scene. Some relationships
(black arrows) can be predicted from an isolated pair, for example
`<crane1, over, dock1>`. Others (red arrows) can only be inferred through other
objects. Knowing `<ship2, parallelly docked at, dock1>` and
`<ship5, parallelly docked at, dock2>` lets the model infer
`<ship2, docking at the different dock with, ship5>`. Likewise,
`<ship1, away from, dock1>` is inferred from the spatial layout together with
ship1's wake.

## The three sub-problems

The paper splits the task into three stages, which map onto the [[CAC Framework]]:

1. **Object detection:** holistic, multi-class and multi-scale. Handled by [[HOD-Net]].
2. **Pair pruning:** keep the high-value pairs without exhaustive N(N−1) pairing.
   Handled by the [[PPG Network]].
3. **Relationship prediction:** context-aware, because many relationships can only be
   inferred through neighbouring objects. Handled by [[RPCM]].

Formally, the paper factorizes the task as
`P(G | I) = P(E | I) · P(E_S, E_O | E, I) · P(R | E_S, E_O, I)`.

## Standard sub-tasks

The paper keeps the three conventional SGG sub-tasks:

- **PredCls:** ground-truth boxes and labels are given; predict the relationships.
- **SGCls:** ground-truth boxes are given; predict the labels and the relationships.
- **SGDet:** predict everything from the raw image.

## Prior SAI SGG work

The earlier SAI SGG datasets and models (GRTRD, RSSGD/MSFN, SRSG/S2SG, AUG) used small
crops and HBB. The paper argues this breaks up long-range object pairs and adds
background noise.
