---
address: c-000013
type: source
title: "STAR Project Page"
created: 2026-12-19
updated: 2026-12-19
status: developing
tags:
  - source
  - webpage
source_type: webpage
author: "STAR authors"
date_published: ""
url: "https://linlin-dev.github.io/project/STAR.html"
source_id: "src-1ccbeb2d7df3e443278f"
sha256: "d678b3b7679609a2be7aee3a4e27a7ccc7a8e5b0ee51d1d32a540e8297f1b578"
authority: official
independence_key: "STAR authors (Li et al., Wuhan University)"
review_state: active
key_claims:
  - "STAR and its object detection and relationship prediction splits are downloadable from Hugging Face and Baidu Drive."
  - "Evaluation servers for both tasks are hosted on Codabench."
related:
  - "[[STAR Dataset]]"
  - "[[SGG-ToolKit]]"
---

# STAR Project Page

**Capture:** `.raw/captured/d678b3b7679609a2be7aee3a4e27a7ccc7a8e5b0ee51d1d32a540e8297f1b578.html`.
This is the raw HTML of the [official STAR project page](https://linlin-dev.github.io/project/STAR.html),
fetched on 2026-12-19 with a single HTTPS GET (13,688 bytes, HTTP 200). Images and
embedded media were not fetched.

## What it adds beyond the paper

The page restates the paper's introduction and dataset description. The durable extras
are its **access links**:

| Resource | Where |
|---|---|
| Object detection data | [Hugging Face: Zhuzi24/STAR](https://huggingface.co/datasets/Zhuzi24/STAR) and Baidu Drive |
| Object detection evaluation | [Codabench competition 3475](https://www.codabench.org/competitions/3475/) |
| Relationship prediction data | [Hugging Face: Zhuzi24/STAR](https://huggingface.co/datasets/Zhuzi24/STAR) and Baidu Drive |
| Relationship prediction evaluation | [Codabench competition 3913](https://www.codabench.org/competitions/3913) |
| Code | [GitHub: Zhuzi24/SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit) |

The object detection Codabench link on the page carries a `secret_key` query
parameter. It is left out above, and the raw capture keeps the original link.

## Notable statements

- The introduction says the toolkit has "**five** SGG methods". The toolbox section
  of the same page, the paper and the README all say "about 30 OBD and **10** SGG methods".
- It reports RPCM margins of 3.52%, 5.17% and 3.80% on HM@1500 for PredCls, SGCls and
  SGDet. Only the SGCls figure matches the v3 paper tables. See
  [[STAR Source Discrepancies]].
- One of its BibTeX entries gives `year={2024}`. The README's entry gives `year={2025}`,
  with the same volume and pages.
- It also announces a related "Five-Billion-Pixels dataset", which was not explored here.
