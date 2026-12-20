---
address: c-000003
type: concept
title: "PPG Network"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - concept
  - method
  - pair-pruning
complexity: advanced
domain: "scene graph generation"
aliases:
  - Pair proposal generation via adversarial reconstruction
  - PPG
related:
  - "[[CAC Framework]]"
  - "[[RPCM]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
claim_ids:
  - clm-ppg-positive-only
  - clm-ppg-vs-baselines
---

# PPG Network

**Pair proposal generation (PPG) via adversarial reconstruction** is stage 2 of the
[[CAC Framework]]. It scores every candidate subject–object pair and keeps the top-k
pairs, so that relationship prediction fits in normal GPU memory.

## Why positive-only

Triplet annotation in large images is never complete, and many unannotated pairs still
hold real relationships. Treating unannotated pairs as negatives, as binary pair
classifiers do in natural-image SGG, is therefore considered unreasonable. PPG learns
only from annotated (positive) pairs.

## How it works

- The input `X` is the union of each pair's spatial and semantic features.
- There are two pair encoder–decoders: **PED1 = D1(E1(·))** and **PED2 = D2(E2(·))**.
  - They are trained adversarially, in the style of a GAN.
  - PED1 reconstructs X and tries to fool PED2.
  - PED2 tries to tell the original X apart from PED1's reconstruction X1.
- **Loss:** `L = (1/n)‖X − X1‖² + (1 − 1/n)‖X − X2‖²`, where `n` is the iteration count.
- **Inference:** set n = 2, rank the pairs by score, and pass the top-k₁ pairs to
  [[RPCM]]. The comparison experiments keep the **top 10,000** pairs.

## Results

Table 5 of [[STAR Paper arXiv 2406.09410v3]] compares pruning methods with RPCM and the
OBB detector, reporting HMR@1500:

| Pruning | PredCls | SGCls | SGDet |
|---|---|---|---|
| Random | 39.44 | 32.46 | 9.46 |
| ABBS (statistics-based) | 41.11 | 32.82 | 9.94 |
| **PPG** | **50.23** | **37.89** | **16.20** |

## Qualitative results

Fig. 10 shows pair-score matrices (about 400 × 400 objects) for one port image:

- **Ground truth:** very sparse, with mostly near-diagonal blocks.
- **ABBS:** scores whole horizontal bands of pairs, so it ranks by class statistics
  rather than by the specific pair.
- **PPG:** a sparse, block-structured matrix that recovers most ground-truth pairs.
  It also assigns high scores to some unannotated but plausible pairs, for example
  `<198-ship, 201-ship>` and `<201-ship, 198-ship>`, shown as green edges.

The authors read ABBS's small gain over random selection as evidence that pair
patterns in large SAI are too complex to capture with statistics. PPG's score
matrices also keep some plausible pairs that were never annotated. They argue that
matching the ground truth's sparsity exactly is not the goal.
