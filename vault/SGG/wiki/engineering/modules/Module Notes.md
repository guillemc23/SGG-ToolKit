---
type: meta
title: "Module Notes"
status: developing
created: 2026-12-20T01:46+01:00
updated: 2026-12-21T21:23+01:00
tags:
  - engineering
  - modules
---

# Module Notes

Each ported `eosgg` module gets a note in this folder, named after the module (for example
`eosgg.ops.rotated`). A note covers the module's purpose, public API, tensor and box conventions,
the legacy source it was ported from, and its parity-test status. See [[Project Rules]] and
[[Package Architecture]].

## Ported modules

| Module | Phase | Added |
| --- | --- | --- |
| [[eosgg.ops.obb]] | 1 | 2026-12-20 02:03 +0100 |
| [[eosgg.ops.hbb]] | 1 | 2026-12-20 02:04 +0100 |
| [[eosgg.ops.rotated]] | 1 | 2026-12-20 02:07 +0100 |
| [[eosgg.ops.roi_align_rotated]] | 1 | 2026-12-20 02:09 +0100 |
| [[eosgg.structures.box_list]] | 1 | 2026-12-20 02:11 +0100 |
| [[eosgg.data.star_annotations]] | 2 | 2026-12-20 02:55 +0100 |
| [[eosgg.data.tiling]] | 2 | 2026-12-20 02:57 +0100 |
| [[eosgg.data.star]] | 2 | 2026-12-20 02:58 +0100 |
| [[eosgg.data.transforms]] | 2 | 2026-12-20 02:59 +0100 |
| [[eosgg.data.collate]] | 2 | 2026-12-20 03:00 +0100 |
| [[eosgg.cli]] | 2 | 2026-12-20 03:02 +0100 |
| [[eosgg.models.backbones]] | 3 | 2026-12-20 03:35 +0100 |
| [[eosgg.models.necks]] | 3 | 2026-12-20 03:37 +0100 |
| [[eosgg.models.detectors]] | 3 | 2026-12-20 03:42 +0100 |
| [[eosgg.models.convert]] | 3 | 2026-12-20 03:35 +0100 |
| [[eosgg.ops.raster]] | 4 | 2026-12-20 14:29 +0100 |
| [[eosgg.models.relation]] | 4 | 2026-12-20 14:36 +0100 |
| [[eosgg.ops.resize]] | 4 | 2026-12-20 14:42 +0100 |
| [[eosgg.models.sgg]] | 4 | 2026-12-20 14:44 +0100 |
| [[eosgg.evaluation]] | 5 | 2026-12-21 01:50 +0100 |
| [[eosgg.ops.polygon]] | 5 | 2026-12-21 12:05 +0100 |
