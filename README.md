# Checkpoint and adaptation sensitivity in tobacco leaf disorder classification under image-level and grouped evaluation

**Chenfeng Long · Zhiyong Tan · Yangjun Deng · Xiang Luo · Lizhuo Zhang**

 College of Information and Intelligence, Hunan Agricultural University · Yuelushan Laboratory ·
 Hunan Provincial Engineering and Technology Research Center for Rural and Agricultural
 Informatization · Information Department, China Guangdong Tobacco Meizhou Ltd

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Study design: TPDD tobacco leaf disorders → off-the-shelf VLM vs compact CNN → frozen-probe / fine-tune adaptation → zero-/few-/full-shot evaluation under image-level vs leaf-grouped splits](assets/teaser.png)

Code, data manifests, precomputed results, and pre-registered protocols released alongside this
study of off-the-shelf vision-language models (VLMs) versus compact CNNs for fine-grained crop
disease diagnosis.

---

## Overview

Agricultural imaging is data-poor and fine-grained, and whether off-the-shelf VLMs can be trusted
for crop disease diagnosis is a consequential question for deployment. This release accompanies a
controlled, seed-paired study on tobacco leaf disorders that compares off-the-shelf CLIP (DFN-CLIP
and LAION-2B, ViT-L/14) against a fine-tuned ResNet-18 across zero-shot, few-shot (K = 1/2/5/10),
and full-data regimes on TPDD — a 16-class tobacco leaf-disorder dataset (1,295 training images;
138-image test set; 15 seeds) — with frozen-probe cross-crop checks on tomato and corn.

The study delineates a clear applicability boundary for off-the-shelf VLMs in fine-grained crop
diagnosis and converts the findings into actionable deployment considerations and a
misdiagnosis-cost-weighted reliability analysis.

## Key results

| Regime | Headline result |
|---|---|
| **Zero-shot** (corrected prompts) | best template **20.3% / 25.4%** (DFN / LAION) vs a **13.0%** majority-class baseline — not a viable shortcut |
| **Full-data frozen probe** | **86.2% / 87.7%** — **62–66 pp** above zero-shot, locating the binding constraint in the decision rule rather than the representations |
| **Few-shot K = 1/2/5** (matched budget) | VLM leads fine-tuned ResNet-18 by **+7.8 to +11.1 pp** (six seed-paired contrasts, Holm-significant under an extended-LR control) |
| **Source-leaf-grouped full data** | both CLIP checkpoints **converge** with the strongest CNN (ConvNeXt-tiny; four-seed pooled 91.1 / 90.8 / 90.2%) |
| **Within-family factorial** | the **adaptation protocol** ranks above parameter scale and pretraining objective |

The few-shot VLM lead is **checkpoint- and recipe-dependent**, not a fixed backbone property: under
source-leaf-grouped replication the two checkpoints rank on opposite sides of ResNet-18.

## Method at a glance

- **Frozen-probe path** — encode images once with a frozen backbone (CLIP / DINOv2), fit a linear
  probe with a validation-selected regularization sweep; no backpropagation through the backbone.
- **Fine-tuning path** — end-to-end fine-tuning of CLIP / ResNet-18 / ConvNeXt / DINOv2 under a
  matched compute budget (K-shot, seed-paired, identical support draws).
- **Leakage control** — *source-leaf-grouped* splits (leaves from the same plant never cross the
  train/test boundary) alongside the standard image-level split.
- **Pre-registration** — contrasts and decision rules are fixed in `plans/protocols/` before the
  corresponding runs are executed.

## Repository structure

```
data/                  label manifests and small experiment inputs (image corpora excluded; see Data)
scripts/
  common/              shared protocol libraries (dataset, model zoo, canonical protocol, K-shot runners)
  experiments/         runs that touch raw images (probes, fine-tuning, zero-shot, grouped replication)
  analysis/            statistical derivations from archived artifacts (paired tests, CIs, multiplicity)
  verify/              consistency gates and provenance / cache-freshness audits
  downloads/           checkpoint and corpus downloaders
  runners/             shell orchestration (waves, chains, GPU queues)
results/               experiment result JSONs — source of truth for every reported number
plans/protocols/       pre-registered contrasts and decision rules
MD5SUMS                checksum manifest for results/ (verify with `md5sum -c MD5SUMS`)
requirements-lock.txt  pinned Python dependency versions
```

## Installation

Python 3.8. Pin the CUDA 12.1 wheel index before installing:

```bash
pip install -r requirements-lock.txt
```

## Reproducing the experiments

Primary results were obtained on a single CUDA GPU. From the repository root:

```bash
python3 scripts/common/canonical_protocol.py         # frozen probes + C-grid sweep
python3 scripts/experiments/cv_protocol.py           # 5-fold CV: frozen probe vs fine-tuned ResNet-18
python3 scripts/experiments/clip_fewshot_probe.py    # K=1/2/5/10 frozen-CLIP probes
python3 scripts/experiments/paired_kshot_a4.py       # seed-paired K-shot CLIP vs ResNet-18
python3 scripts/experiments/zero_shot_clean.py       # 14-template zero-shot
python3 scripts/experiments/clip_finetune.py         # fine-tuned CLIP, full data
```

Source-leaf-grouped replication (leakage control):

```bash
python3 scripts/experiments/grouped_finetune_clip_canonical_20261205.py
python3 scripts/experiments/grouped_convnext_canonical_20261205.py
python3 scripts/experiments/grouped_resnet50_canonical_20261205.py
python3 scripts/experiments/grouped_multiseed_20261211.py
```

Experiment scripts are resumable (per-cell checkpoints under `data/.ckpt_*.json`) and write results
to `results/*.json`.

## Data

The image corpora are **not** distributed with this repository.

| Corpus | Source |
|---|---|
| TPDD (tobacco leaf disorder) | `TamAko783/TPDD_Honglin_CLS`, a public Hugging Face Hub release |
| TLD (external cross-dataset check) | `scripts/downloads/download_tld.py` with `data/tld_test_manifest.json` |
| PlantVillage tomato / corn | public PlantVillage release |
| Field images (246) | available on request |

Precomputed feature stores (roughly 2 GB) and the re-derived TPDD image set are available on
request. `scripts/common/dataset.py` expects the TPDD corpus laid out as:

```
data/tpdd/
  train/        <class_name>/*.jpg + labels.json
  validation/   <class_name>/*.jpg + labels.json
  test/         <class_name>/*.jpg + labels.json
```

with `labels.json` entries of the form `{"image": "<class>/<file>.jpg", "label": "<class>"}`. Set
`TPDD_DATA_ROOT` if the corpus lives elsewhere.

> **Data note.** The early low-resolution TPDD release used in preliminary work is no longer
> available; the corpus was rebuilt from the public source at higher resolution (2026-09-28). This
> shifted the fine-tuned ResNet full-data mean from 86.4% to 87.7% (+1.3 pp, Welch p = 0.15, not
> significant). It is recorded here for completeness.

## Verification

```bash
md5sum -c MD5SUMS                                 # integrity of results/ (expect all OK)
python3 scripts/verify/verify_cache_freshness.py  # feature-store freshness gate
```

## Citation

If you use this release, please cite:

```bibtex
@misc{long2026checkpoint,
  title = {Checkpoint and adaptation sensitivity in tobacco leaf disorder classification
           under image-level and grouped evaluation},
  author = {Long, Chenfeng and Tan, Zhiyong and Deng, Yangjun and Luo, Xiang and Zhang, Lizhuo},
  year = {2026},
  note = {Under review}
}
```

## License

Released under the MIT License — see `LICENSE`.