---
address: c-000007
type: concept
title: "STAR Dataset"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - concept
  - dataset
  - remote-sensing
complexity: intermediate
domain: "remote sensing scene graph generation"
aliases:
  - STAR
  - Scene graph generaTion in lArge-size satellite imageRy
related:
  - "[[SGG in Large-Size Satellite Imagery]]"
  - "[[CAC Framework]]"
  - "[[STAR Benchmark Results]]"
  - "[[SGG-ToolKit]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
  - "[[STAR Project Page]]"
  - "[[SGG-ToolKit Repository Docs]]"
claim_ids:
  - clm-star-dataset-scale
  - clm-star-image-coverage
  - clm-star-annotation-scheme
  - clm-star-splits
  - clm-star-class-distribution
---

# STAR Dataset

**STAR** (Scene graph generaTion in lArge-size satellite imageRy) is the first
large-scale dataset for scene graph generation (SGG) and oriented object detection
(OBD) in large-size very-high-resolution (VHR) satellite imagery. It is the data
foundation of [[SGG in Large-Size Satellite Imagery]].

## Key statistics

From Table 1 of [[STAR Paper arXiv 2406.09410v3]]:

| Property | Value |
|---|---|
| Object instances | 219,120 |
| Object classes | 48 |
| Objects per image (mean) | 172.1 |
| Triplets | 400,795 |
| Relationship classes | 58 fine-grained in 8 major groups |
| Relationships per image (mean) | 314.8 |
| Annotation type | OBB (HBB derivable) |
| GSD | 0.15 – 1.0 m |
| Image size | 512 × 768 up to 27,860 × 31,096 px |

The headline figures elsewhere are rounded to "over 210K objects, over 400K triplets".
For comparison, the previous SAI SGG datasets are much smaller: GRTRD has 19,904
objects and 18,602 triplets on 600 px images, and RSSGD uses 224 px images.

## Image coverage

- **1,273 images**, collected from Google Earth at more than 1,200 sites worldwide.
- **11 scenario types:** airports, ports, wind, nuclear and thermal power stations,
  construction sites, sports venues, service areas, toll stations, traffic bridges
  and dams.
- **Geography (Fig. 2):** the sites are spread over every inhabited continent. The
  densest clusters are in East Asia, Europe and North America, with sparser coverage
  in South America, Africa and Oceania. This is read off the map; the paper gives no
  per-region counts.

## Annotation scheme

- **Objects.** Each object is an oriented box given as four clockwise corner points
  `(x1,y1,…,x4,y4)`, drawn with RoLabelImg. Examples of fine-grained classes:
  truck parking vs. car parking, containment vessel, lattice tower, smoke and vapor.
  Smoke and vapor indicate whether a power plant is operating.
- **Relationships.** There are 8 major groups: parking status, spatial topology,
  functional description, movement status, distance warning, circuit layout,
  construction status and emission status. Together they hold 58 sub-classes.
  Relationships are one-to-many and rotation-invariant.
- **Process.** Six SAI experts wrote the rules. Nine trained annotators followed
  them, with two annotators and one checker per image. The main authors then did
  cross-sampling quality checks.

## Characteristics that make it hard

- Extreme aspect ratios (runways, bridges, gravity dams) and large scale gaps, both
  within a class and between classes.
- **Sparse high-value pairs:** up to 6,800 objects in a single image, which means more
  than 40M candidate triplets.
- High intra-class variation and inter-class similarity among relationships, for
  example `<ship, away from, dock>` vs. `<ship, approach, dock>`.
- Long-tailed distributions. The most frequent objects are small: cars, airplanes,
  tanks and boats. The most frequent relationships are parking relations.

## Class distribution

These figures are read from Figs. 3 and 4 of [[STAR Paper arXiv 2406.09410v3]]. The
proportions are printed on Fig. 4. The absolute counts are approximate values read off
the Fig. 3 bar charts, and they agree with proportion × total.

| Top objects | Share | ≈ Count |
|---|---|---|
| car | 42.430% | ~93,000 |
| airplane | 9.210% | ~20,000 |
| tank | 6.892% | ~15,000 |
| boat | 5.898% | ~13,000 |
| taxiway | 5.138% | ~11,000 |
| ship | 3.901% | ~8,500 |
| boarding_bridge | 3.883% | ~8,500 |

| Top relationships | Group | Share |
|---|---|---|
| parked alongside with | parking | 12.341% |
| parking in the different apron with | parking | 11.790% |
| parallelly parked on | parking | 9.386% |
| parking in the same apron with | parking | 9.085% |
| over | spatial topology | 6.573% |
| in the same parking with | parking | 5.284% |
| connect | spatial topology | 4.321% |
| not co-storage with | functional | 4.240% |

- **The long tail is extreme.** Many object classes are below 0.1%, including
  gas_station 0.025%, ship_lock 0.017%, toll_gate 0.023% and stadium 0.010%. Several
  relationships are below 0.01%: pass under 0.004%, running along the different runway
  with 0.004%, and pass through 0.009%.
- **Parking relationships dominate.** The four biggest classes alone make up about 43%
  of all triplets. This is one reason mMR@K matters (see [[STAR Evaluation Metrics]]).
- **Example triplets from Fig. 3b:**
  - `<airplane, parked alongside with, airplane>`
  - `<tank, co-storage with, tank>`
  - `<car, within danger distance of, car>`
  - `<tower_crane, working on, unfinished_building>`
  - `<car, incorrectly parked on, truck_parking>`
  - `<substation, indirectly transmit electricity to, lattice_tower>`
  - `<cooling_tower, slightly emit, vapor>`
  - `<ship, pass under, bridge>`

## Splits and access

- Train/val/test = **60% / 20% / 20%**, split by instance count and scenario type.
- Data is on [Hugging Face: Zhuzi24/STAR](https://huggingface.co/datasets/Zhuzi24/STAR)
  and Baidu Drive. Codabench hosts the evaluation servers. See [[STAR Project Page]].
- For the on-disk layout the toolkit expects, see [[SGG-ToolKit#Dataset setup]].
