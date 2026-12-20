---
address: c-000008
type: concept
title: "STAR Evaluation Metrics"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - concept
  - evaluation
complexity: intermediate
domain: "scene graph generation evaluation"
aliases:
  - MR@K
  - mMR@K
  - HMR@K
related:
  - "[[STAR Benchmark Results]]"
  - "[[SGG in Large-Size Satellite Imagery]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
  - "[[SGG-ToolKit Repository Docs]]"
claim_ids:
  - clm-star-metrics-definition
---

# STAR Evaluation Metrics

## Object detection

The paper uses **mAP** computed as in PASCAL VOC 07, at IoU 0.5.

## Scene graph generation

Relationship labels in STAR are **one-to-many**: a single pair can carry several
relationships. The usual single-label metrics are therefore generalized:

| Metric | Meaning |
|---|---|
| **MR@K** | Multi-label recall@K, the multi-label version of R@K |
| **mMR@K** | Mean multi-label recall@K, averaged over relationship classes, so it rewards tail classes |
| **HMR@K** | Harmonic mean of MR@K and mMR@K. This is the paper's main overall metric |

- **True positive:** the predicted triplet matches a ground-truth
  `<subject, relationship, object>` **and** both the subject and object boxes have
  IoU ≥ 0.5 with the ground truth.
- **K = 1,500 / 2,000**, instead of the natural-image convention of 50 / 100. Large
  images hold far more triplets per image (314.8 relationships per image on average
  in STAR).
- Results are reported for **PredCls**, **SGCls** and **SGDet**. See
  [[SGG in Large-Size Satellite Imagery#Standard sub-tasks]].

Note that the project page writes the main metric as "HM@1500"; the paper calls it
**HMR@1500**.
