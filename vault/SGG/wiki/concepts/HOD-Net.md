---
address: c-000002
type: concept
title: "HOD-Net"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - concept
  - method
  - object-detection
complexity: advanced
domain: "oriented object detection"
aliases:
  - Holistic multi-class object detection network
related:
  - "[[CAC Framework]]"
  - "[[STAR Benchmark Results]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
  - "[[SGG-ToolKit Repository Docs]]"
claim_ids:
  - clm-hodnet-obb-map
  - clm-hodnet-hbb-map
---

# HOD-Net

The **holistic multi-class object detection network** is stage 1 of the
[[CAC Framework]]. It works on the whole large image rather than on crops (which cut
large objects apart) or a downsampled copy (which loses small objects).

## Design

- It extends **HBD-Net**, a single-class bridge detector for large VHR images, to many
  classes. HBD-Net fuses multi-scale context through a **dynamic image pyramid (DIP)**
  and uses its SDFF architecture.
- **Loss:** per-pyramid-layer classification plus regression loss, summed over the
  M DIP layers.
  - For OBB, the regression weights come from HBD-Net's SSRW strategy.
  - Regression uses smooth-L1.
- **Hierarchical adaptive weighting:** a learnable per-class weight vector multiplies
  the network's class confidence in each layer. This lets each pyramid level focus
  on different categories.

## Results

From Tables 2 and 3 of [[STAR Paper arXiv 2406.09410v3]], mAP at IoU 0.5 on the STAR
test set:

| Setting | ResNet-50 | Swin-L |
|---|---|---|
| HBB | 45.2 (best R50 baseline: GCL 34.4) | 53.7 in Table 2 / 53.2 in Table 3 |
| OBB | 43.6 (best R50 baseline: ReDet 39.1) | 55.9 |

With a Swin-L backbone, **resizing** and **cropping** compare as follows (Table 3):

- **HBB:** Faster R-CNN reaches 33.7 (resizing) and 42.6 (cropping), against
  HOD-Net's 53.2.
- **OBB:** Oriented R-CNN reaches 30.9 (resizing) and 41.9 (cropping), against
  HOD-Net's 55.9.

The largest gains are on extreme-aspect-ratio classes. For OBB with Swin-L:

| Class | HOD-Net | Every other detector in Table 2 |
|---|---|---|
| Runway | 35.7 | 0.0 |
| Ship lock | 46.9 | 0.0 |
| Gravity dam | 78.6 | 11.4 at most |

The two Swin-L HBB figures disagree, and some improvement deltas in the text don't
match the tables. The Table 3 HBB row also differs class by class from Table 2 (boat
11.7 vs 11.8, gravity dam 36.3 vs 40.3), which points to a separate run rather than a
typo. See [[STAR Source Discrepancies]].

## Qualitative results

Fig. 8 compares ground truth with resizing, cropping and HOD-Net, for both HBB and OBB,
on an airport scene and a port scene. It shows multi-scale, small and large objects
separately. The authors' reading of the figure:

- **Cropping** breaks large objects such as docks and aprons.
- **Resizing** misses small objects such as airplanes, boats, cranes and boarding
  bridges.
- **HOD-Net** comes close to the ground truth on extreme-aspect-ratio objects such as
  runways.

## Weights

The Swin-L OBB and HBB checkpoints used in the paper are published at
[Hugging Face: Zhuzi24/STAR_OBJ_REL_WEIGHTS](https://huggingface.co/Zhuzi24/STAR_OBJ_REL_WEIGHTS).
[[SGG-ToolKit]] loads them through `--mm_weight`.
