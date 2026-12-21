---
address: c-000006
type: concept
title: "STAR Benchmark Results"
created: 2026-12-19
updated: 2026-12-21T11:31+01:00
status: developing
tags:
  - concept
  - benchmark
complexity: intermediate
domain: "remote sensing benchmarks"
related:
  - "[[STAR Dataset]]"
  - "[[STAR Evaluation Metrics]]"
  - "[[HOD-Net]]"
  - "[[RPCM]]"
sources:
  - "[[STAR Paper arXiv 2406.09410v3]]"
  - "[[SGG-ToolKit Repository Docs]]"
claim_ids:
  - clm-hodnet-obb-map
  - clm-rpcm-sgcls-obb
---

# STAR Benchmark Results

These are highlights from the paper's Tables 2 and 4, which `METRICS.md` in
[[SGG-ToolKit]] reproduces. The full per-class tables are in the raw METRICS capture.
All numbers are percentages on the STAR test set.

## Object detection (mAP, 1x schedule)

| Type | Best ResNet-50 baseline | HOD-Net (R50) | HOD-Net (Swin-L) |
|---|---|---|---|
| HBB (6 baselines) | GCL 34.4 | 45.2 | 53.7 |
| OBB (29 baselines) | ReDet 39.1 | 43.6 | 55.9 |

- In OBB, every baseline scores 0.0 on **runway** and **ship lock**, and at most 11.4 on
  **gravity dam** (LSKNet-S). HOD-Net (Swin-L) reaches 35.7, 46.9 and 78.6 on them.
- Small, frequent classes such as cars and airplanes vary much less from detector to
  detector. For example, OBB airplane AP is around 89 for most methods.

## Scene graph generation (HMR@1500)

All SGG baselines use HOD-Net as the detector.

| Detector | Task | Best baseline | RPCM | Gain |
|---|---|---|---|---|
| HBB | PredCls | PE-Net 45.82 | **48.33** | +2.51 |
| HBB | SGCls | SHA 29.81 | **32.73** | +2.92 |
| HBB | SGDet | SHA 18.41 | **19.24** | +0.83 |
| OBB | PredCls | PE-Net 46.58 | **50.23** | +3.65 |
| OBB | SGCls | Motif 32.72 | **37.89** | +5.17 |
| OBB | SGDet | SHA 14.93 | **16.20** | +1.27 |

The gains above are computed from the table values. The paper states the OBB SGCls
and SGDet gains explicitly, and they match.

## Observations

- **SGDet is much harder than PredCls:** HMR is about 16–20 versus about 48–50.
  Detection quality is the main bottleneck.
- **On plain MR@K**, GPS-Net (HBB) and GPS-Net/SHA (OBB) beat RPCM in PredCls. RPCM's
  advantage comes from **mMR**, meaning it does better on tail relationship classes.
- **OBB versus HBB:** OBB helps SGCls with RPCM (37.89 vs 32.73) but hurts SGDet
  (16.20 vs 19.24).
- The six SGG baselines are IMP (CVPR'17), Motif (CVPR'18), GPS-Net (CVPR'20),
  SHA (CVPR'22), HETSGG (AAAI'23) and PE-Net (CVPR'23).

## Reproduced in eosgg

[[Phase 5 Evaluation]] scores the published weights with [[eosgg.evaluation]] on the test
split (2026-12-21 11:31 +0100). Scene graphs match the paper within 0.23 points: HMR@1500
is 50.11 (paper 50.23) for OBB PredCls, 37.81 (37.89) for OBB SGCls and 48.25 (48.33) for
HBB PredCls. The OBB HOD-Net reaches 51.80 mAP against 55.9 on the same ground truth; part of
the gap is the legacy half-resolution inference (cars, airplanes and boarding bridges fall
short), and the rest is still open.

Update (2026-12-21 21:48 +0100): scoring 1024 px split patches gives only 43.76 mAP, so the
paper did not use patch-level scoring. Merging full-resolution detections with the pyramid
and scoring whole images gives **54.04**, and ship, boat, car, airplane and lattice tower
then match the paper within 0.25 points. The paper's run likely detected at full resolution
everywhere, while the released code refines only around ships. Details in
[[Phase 5 Evaluation]].
