# Citation Audit Report - Fine-Tuning or Frozen Probes? A Protocol-Controlled Comparison of CLIP and ResNet-18 for Tobacco Leaf-Disorder Classification

**Date**: 2026-11-28
**Generator**: `scripts/audit_references.py` (re-runnable; `--refresh` to re-fetch). Audit record of registry responses: `data/reference_audit_cache.json`.
**Bib source**: inline `\begin{thebibliography}{99}` (33 `\bibitem`).
**Cited keys**: 33
**Verdict**: **PASS** (PASS=33, MISMATCH=0, UNRESOLVED=0; parity_ok=True, order_strict=True)

## Summary

| Verdict | Count |
|---|---|
| PASS (real + metadata matches + parity clean) | 33 |
| MISMATCH (metadata drift) | 0 |
| UNRESOLVED (registry unreachable / no id) | 0 |

## Parity & order

- cited-not-in-bib: none
- bib-not-cited: none
- first-appearance order strict: True
- out-of-order keys: none

## Per-entry

| key | Verdict | Title | First author | Year | Via |
|---|---|---|---|---|---|
| radford2021learning | PASS | Learning Transferable Visual Models From Natural Language Supervision | Alec Radford | 2021 | arxiv |
| pdclip2026 | PASS | PD-CLIP: A contrastive language-image pre-training framework for zero-shot fine-grained plant disease diagnosis | Xie | 2026 | crossref |
| huang2021gloria | PASS | GLoRIA: A Multimodal Global-Local Representation Learning Framework for Label-efficient Medical Image Recognition | Huang | 2021 | crossref |
| liu2024remoteclip | PASS | RemoteCLIP: A Vision Language Foundation Model for Remote Sensing | Liu | 2024 | crossref |
| scold2025 | PASS | A vision-language foundation model for leaf disease identification | Nguyen Quoc | 2026 | crossref |
| bioclip2 | PASS | BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning | Gu | 2025 | crossref |
| lpplus | PASS | LP++: A Surprisingly Strong Linear Probe for Few-Shot CLIP | Huang | 2024 | crossref |
| shi2026registers | PASS | Vision Transformers Need More Than Registers | Cheng Shi | 2026 | arxiv |
| cherti2023reproducible | PASS | Reproducible Scaling Laws for Contrastive Language-Image Learning | Cherti | 2023 | crossref |
| zhai2023sigmoid | PASS | Sigmoid Loss for Language Image Pre-Training | Zhai | 2023 | crossref |
| deng2009imagenet | PASS | ImageNet: A large-scale hierarchical image database | Deng | 2009 | crossref |
| stevens2024bioclip | PASS | BioCLIP: A Vision Foundation Model for the Tree of Life | Stevens | 2024 | crossref |
| shinoda2025agrobench | PASS | AgroBench: Vision-Language Model Benchmark in Agriculture | Shinoda | 2025 | crossref |
| liu2025finegrained | PASS | Fine-grained multi-modal prompt learning for vision–language models | Liu | 2025 | crossref |
| zhou2022learning | PASS | Learning to Prompt for Vision-Language Models | Zhou | 2022 | crossref |
| cropdpkg2025 | PASS | A knowledge graph for crop diseases and pests in China | Yan | 2025 | crossref |
| argueso2020fewshot | PASS | Few-Shot Learning approach for plant disease classification using images taken in the field | Argüeso | 2020 | crossref |
| liang2021cotton | PASS | Few-shot cotton leaf spots disease classification based on metric learning | Liang | 2021 | crossref |
| plantvillage2016 | PASS | Using Deep Learning for Image-Based Plant Disease Detection | Mohanty | 2016 | crossref |
| smith2026roots | PASS | A systematic comparison of transformers and ConvNets for root segmentation across nine datasets | Smith | 2026 | crossref |
| lin2022tpdd | PASS | Tobacco plant disease dataset | Lin | 2022 | crossref |
| lin2024tla | PASS | A few-shot learning method for tobacco abnormality identification | Lin | 2024 | crossref |
| tld | PASS | TLD (Tobacco_Leaf_Diseases) test split - local materialization |  | None | local (offline) |
| plantvillage_mendeley | PASS | Data for: Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network | J | 2019 | datacite |
| fang2023data | PASS | Data Filtering Networks | Alex Fang | 2023 | arxiv |
| ilharco2022openclip | PASS | OpenCLIP | Ilharco | 2021 | datacite |
| he2016deep | PASS | Deep Residual Learning for Image Recognition | He | 2016 | crossref |
| hu2022lora | PASS | LoRA: Low-Rank Adaptation of Large Language Models | Edward J. Hu | 2021 | arxiv |
| liu2022convnext | PASS | A ConvNet for the 2020s | Zhuang Liu | 2022 | arxiv |
| dinov2 | PASS | DINOv2: Learning Robust Visual Features without Supervision | Maxime Oquab | 2023 | arxiv |
| cxr2026frozen | PASS | Frozen Foundation-Model Embeddings Discard Small-Lesion Signal in Chest Radiography: Implications for Pre-Deployment Evaluation | Raajitha Muthyala | 2026 | arxiv |
| dinov3mil2026 | PASS | DINOv3-MIL: Per-Kidney Multi-Label Tumour and Cyst Detection from Foundation-Model Patch Tokens on KiTS23 | Vishalakshi M | 2026 | arxiv |
| traceclip2026 | PASS | TraceCLIP: Recovering Local Semantics from Patch-to-CLS Contributions | Xinran Liu | 2026 | arxiv |

## Flagged entries (detail)

None.
## Local ground-truth verification (offline)

For registry-less community datasets, the entry is additionally checked offline against the tracked image/label manifest (image and class counts), so the check is reproducible from a clean clone. On-disk image availability is reported but is not required, since image corpora are not versioned.

### `tld` - PASS (local-verified)
- local manifest: `data/tld_local_manifest.json`
- images: 1392 (manuscript claims 1392; images_ok=True)
- classes: 10 (manuscript claims 10; classes_ok=True)
- images on disk: 1392 missing=0 (informational; images are not versioned)
- classes: Brown spot, Frogeye, Healthy, Mosaic, Potato virus Y, Target spot, Weather fleck, alternaria alternata, cercospora nicotianae, no cercospora nicotianae or alternaria alternata present

## Method notes
- Every `\bibitem` resolved independently against a canonical registry (Crossref REST, DataCite, arXiv API, HuggingFace API; Semantic Scholar for abstracts), not by recall. Title match is a >=60% content-word overlap; first-author surname and year (<=1y tolerance) must also agree.
- Registry responses are cached in `data/reference_audit_cache.json` (local, not versioned). Re-running without `--refresh` uses that cache, or fetches live when an entry is missing; `--refresh` re-fetches every entry.
- Registry-less community datasets listed in `LOCAL_VERIFY` are checked offline against the tracked manifest. If the image/class counts agree with the manuscript's claims, the entry is promoted from UNRESOLVED to PASS and flagged `local_verified`; on-disk images are optional. This only fires when the online registry cannot resolve.
