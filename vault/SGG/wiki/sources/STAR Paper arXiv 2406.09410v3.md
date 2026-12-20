---
address: c-000012
type: source
title: "STAR Paper (arXiv 2406.09410v3)"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - source
  - paper
  - scene-graph-generation
  - remote-sensing
source_type: paper
author: "Yansheng Li, Linlin Wang, Tingzhu Wang, Xue Yang, Junwei Luo, Qi Wang, Youming Deng, Wenbin Wang, Xian Sun, Haifeng Li, Bo Dang, Yongjun Zhang, Yi Yu, Junchi Yan"
date_published: 2024-07-03
url: "https://arxiv.org/abs/2406.09410"
source_id: "src-e47970a529ca4cd13a20"
sha256: "3df5697dbe3a3d2f1dd447c8d3c842f766adc9bbfe7cf530995c9695d220160c"
authority: primary
independence_key: "STAR authors (Li et al., Wuhan University)"
review_state: active
key_claims:
  - "STAR has 219,120 object instances in 48 classes and 400,795 triplets in 58 relationship classes."
  - "The CAC framework cascades HOD-Net, PPG and RPCM for SGG in large-size satellite imagery."
  - "RPCM leads the benchmark on mMR@K and HMR@K in most settings."
related:
  - "[[STAR Dataset]]"
  - "[[CAC Framework]]"
  - "[[STAR Benchmark Results]]"
---

# STAR Paper (arXiv 2406.09410v3)

**Capture:** `.raw/captured/3df5697dbe3a3d2f1dd447c8d3c842f766adc9bbfe7cf530995c9695d220160c.pdf`
(staged from `inbox/2406.09410v3.pdf`). Online version: [arXiv 2406.09410](https://arxiv.org/abs/2406.09410).

## Bibliographic details

- **Title:** STAR: A First-Ever Dataset and A Large-Scale Benchmark for Scene Graph
  Generation in Large-Size Satellite Imagery.
- **Version read:** arXiv v3, stamped `[cs.CV] 3 Jul 2024`, 18 printed pages.
- **Published venue (per the repo README citation):** IEEE TPAMI, vol. 47, no. 3,
  pp. 1832–1849, 2025, DOI `10.1109/TPAMI.2024.3508072`.
- **Affiliations:** mainly the School of Remote Sensing and Information Engineering,
  Wuhan University, with co-authors from Shanghai AI Laboratory, NWPU, Cornell,
  China Three Gorges University, AIRCAS, Central South University, Southeast
  University and Shanghai Jiao Tong University.

## Extraction notes

- **First pass (`ingest-star-sgg-toolkit-1`):** text was extracted from the PDF
  content streams with a standard-library script. Ligatures were lost and figures
  were not read.
- **Second pass (`ingest-star-figures-1`):** poppler 26.12 was installed, and all
  pages containing figures were rendered at 110 dpi, plus 260–300 dpi crops of
  Figs. 3–4. All 11 figures were read, and Sections 5.4 and 5.5.1 are now complete.
  The `pdftotext -layout` output was used to cross-check the table values.
- **Still not read:** the fine text inside the small scene-graph panels of Figs. 9
  and 11 is too small to read at these resolutions. Their captions and the
  surrounding text were used instead.

## Figures

| Fig. | Content | Summarized in |
|---|---|---|
| 1 | Port example: OBD result, a full scene graph, and isolated-pair vs. context-inferred relationships | [[SGG in Large-Size Satellite Imagery#Why context matters]] |
| 2 | World map of the sampled sites, with example scene graphs for each of the 11 scenario types | [[STAR Dataset#Image coverage]] |
| 3 | Long-tailed object and relationship histograms with example triplets | [[STAR Dataset#Class distribution]] |
| 4 | Sankey-style object-to-relationship interaction map with class proportions | [[STAR Dataset#Class distribution]] |
| 5 | Examples of intra-class variation and inter-class similarity (away from / approach) | [[STAR Dataset#Characteristics that make it hard]] |
| 6 | Full CAC architecture | [[CAC Framework#Architecture details]] |
| 7 | PBA module: entity and relationship context augmentation | [[RPCM#Progressive bi-context augmentation (PBA)]] |
| 8 | Qualitative detection results: resizing vs. cropping vs. HOD-Net | [[HOD-Net#Qualitative results]] |
| 9 | Qualitative SGG results: HETSGG vs. PE-Net vs. RPCM | [[RPCM#Qualitative results]] |
| 10 | Pair score matrices: GT vs. ABBS vs. PPG | [[PPG Network#Qualitative results]] |
| 11 | Effect of the number of PBA iterations on lattice-tower relationships | [[RPCM#Ablations]] |

## Summary

The paper defines a new task, **SGG in large-size very-high-resolution (VHR) satellite
imagery (SAI)**, and makes four contributions:

1. **[[STAR Dataset]].** The first large-scale SGG dataset for large-size VHR SAI.
2. **[[CAC Framework]].** A context-aware cascade cognition framework with three stages:
   [[HOD-Net]] for object detection, the [[PPG Network]] for pair pruning, and [[RPCM]]
   for relationship prediction.
3. **[[SGG-ToolKit]].** An open-source toolkit with "about 30 OBD methods and 10 SGG
   methods".
4. **A benchmark.** See [[STAR Benchmark Results]], evaluated with the metrics in
   [[STAR Evaluation Metrics]].

## Key arguments

- Methods that crop large images break large objects such as runways and docks.
  Methods that resize them lose small objects such as cars and boats. Holistic
  processing at full size is therefore argued to be necessary (Sec. 4.1, Table 3).
- Exhaustive pairing does not scale. The paper says one image can hold up to 6,800
  objects, which gives more than 40,000,000 candidate triplets (Sec. 3.2.1).
- Many object pairs carry relationships that were never annotated. Treating
  unannotated pairs as negatives is therefore unreasonable, which motivates the
  positive-only PPG design (Sec. 1, Sec. 4.2).
- Relationships in SAI are treated as rotation-invariant ("absolute"), so compass
  words such as east and west were left out of the label set (Sec. 3.1.2).

## Limitations noted while reading

- The SGG baselines were all run on top of the authors' own HOD-Net detector, so the
  SGDet comparisons depend on that one detector (Sec. 5.4).
- The paper's text and tables disagree in places. See [[STAR Source Discrepancies]].
