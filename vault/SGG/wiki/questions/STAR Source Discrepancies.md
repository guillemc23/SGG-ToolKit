---
address: c-000010
type: question
title: "STAR Source Discrepancies"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - question
  - provenance
question: "Where do the STAR paper, project page and repository docs disagree, and which value should be trusted?"
assessment: contested
related:
  - "[[STAR Benchmark Results]]"
  - "[[HOD-Net]]"
  - "[[SGG-ToolKit]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
  - "[[STAR Project Page]]"
  - "[[SGG-ToolKit Repository Docs]]"
claim_ids:
  - clm-page-rpcm-margins
  - clm-toolkit-method-count
  - clm-hodnet-hbb-map
  - clm-star-publication
---

# STAR Source Discrepancies

All three sources come from the same author group, so none of them can independently
confirm another. These disagreements are kept as found, without picking a winner.

## RPCM margin figures

- **Project page:** "RPCM outperforms the SOTA method with a large margin of 3.52%,
  5.17%, and 3.80% on HM@1500 for PredCls, SGCls, and SGDet".
- **Paper v3, Table 4:** the best-baseline gaps in HMR@1500 work out to the following:

  | Task | OBB | HBB |
  |---|---|---|
  | PredCls | +3.65 | +2.51 |
  | SGCls | +5.17 | +2.92 |
  | SGDet | +1.27 | +0.83 |

  The paper's own text states +5.17 (SGCls) and +1.27 (SGDet).
- **Assessment:** only 5.17 matches. One *possible* explanation is that the page quotes
  an earlier paper version, but that is unverified. **Prefer the v3 tables.**

## Toolkit method count

- **Paper abstract, README, and the project page's toolbox section:** "about 30 OBD
  and 10 SGG methods".
- **Project page introduction:** "an SGG toolkit with five SGG methods".
- **README weights table:** lists 7 relationship predictors.
- **Status:** unresolved. Counting the actual predictor implementations in the code
  would settle it.

## HOD-Net Swin-L HBB mAP

- **Paper Table 2 and METRICS.md:** 53.7.
- **Paper Table 3 and Sec. 5.3 text:** 53.2.

The per-class values in the two rows also differ (boat 11.8 vs 11.7, car 36.7 vs
36.6, gravity dam 40.3 vs 36.3), so Table 3 is most likely a separate training run.
The paper doesn't explain why. Checked against the `pdftotext -layout` output.

## OBB improvement deltas in Sec. 5.3

The text says HOD-Net improves on Oriented R-CNN (cropping/resizing) by
**12.9% / 23.9%**. Computed from Table 3 (55.9 vs 41.9 / 30.9), the gaps are
**14.0 / 25.0**. The HBB deltas in the same sentence, 10.6 / 19.5, do match their
table.

## Publication year

- **README BibTeX:** TPAMI vol. 47, no. 3, pp. 1832–1849, **2025**.
- **Project page, first BibTeX entry:** the same volume and pages, but `year={2024}`.

The DOI suffix `TPAMI.2024.3508072` probably reflects early-access assignment in 2024.
That is an inference, not something the sources state.
**Cite as 2025.**

## Minor items

- **GWD venue:** paper Table 2 labels it "ICML'23", but its reference [78] and
  METRICS.md give ICML 2021.
- **Detector mismatch in the README training example:** the example pairs
  `--mm_config configs/RSOBB/STAR_obb_predcls_sgcls.py` with
  `HBB_swin_L_OBD.pth` and adds the comment "or OBB_swin_L_OBD.pth". Check that the
  detector type matches `Type` before running.
