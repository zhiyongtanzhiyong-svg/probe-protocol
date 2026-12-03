# Fine-Tuning or Frozen Probes?

Reproducibility release for the manuscript *"Fine-Tuning or Frozen Probes? A Matched-Search Comparison of CLIP and ResNet-18 for Tobacco Leaf-Disorder Classification"* (Long, Tan, Deng, Luo, Zhang).

Code and data release: <https://github.com/zhiyongtanzhiyong-svg/probe-protocol>.

**Core finding.** For fine-grained tobacco leaf-disorder classification, the CLIP-versus-ResNet-18 ordering is set by the adaptation protocol, not by the data regime. Under a matched-configuration search (matched search size and selection procedure, not equal compute), fine-tuned CLIP leads at K=1/2/5 and, for DFN-CLIP, at K=10; frozen probes at default regularization tie or trail. The boundary is within-crop: the field check is directional, not an external validation.

---

## Repository layout

```
manuscript/     manuscript source, compiled PDF, abstract, highlights, figures
data/           result JSONs and label manifests — source of truth for reported numbers
scripts/        experiment, analysis, and figure-generation code
protocols/      pre-registered contrasts and decision rules
tests/          consistency gate between data/ and the manuscript
```

Results are written as `data/*.json`, and the manuscript is written against those files. The canonical gate is `tests/check_tex_vs_data.py`; `tests/check_tex_vs_data_v1.py` has been retired.

---

## Quick start (CPU only, seconds)

From the repository root:

```bash
python3 scripts/generate_figures.py      # four figures -> manuscript/figures/
python3 scripts/fig_grid_plateau.py      # fifth figure (hyperparameter grid)
python3 tests/check_tex_vs_data.py       # must print "N/N consistent"
cd manuscript && pdflatex probe-protocol.tex  # rebuild the manuscript
```

Four figures regenerate from tracked data. The t-SNE panel (`fig_feature_space`) needs the feature store `data/clip_features_clean.npz`, available from the authors on request; the generator skips it with a notice when the store is absent. Its PDF is versioned in `manuscript/figures/`, so the manuscript compiles from a clean clone.

`tests/check_tex_vs_data.py` re-derives the headline numbers from `data/*.json` and checks that the manuscript reports them. It is a consistency gate, not a re-estimation of the statistical analysis; the experiment scripts below regenerate the underlying results.

## Reproducing the experiments (CUDA GPU)

Primary results were obtained on an RTX 4070 Ti; the DINOv2 control used an A100-80GB.

```bash
python3 scripts/canonical_protocol.py       # frozen probes + C sweep
python3 scripts/canonical_fig_artifacts.py  # deterministic features + paired predictions
python3 scripts/cv_protocol.py              # 5-fold CV
python3 scripts/clip_fewshot_probe.py       # K=1/2/5/10 probes
python3 scripts/paired_kshot_a4.py          # seed-paired ResNet few-shot
python3 scripts/zero_shot_clean.py          # 14-template zero-shot
python3 scripts/clip_finetune.py --out data/clip_finetune.json
python3 scripts/dinov2_finetune_kshot.py --full   # or --k 1|2|5|10
```

DINOv2 ViT-L/14 weights: official LVD-142M (`facebook/dinov2-large`), SHA256
`d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`, stored at
`checkpoints/dinov2/dinov2_vitl14_pretrain.pth`. The script verifies the checksum before training.
Scripts that use the Hugging Face Hub honour `HF_ENDPOINT` so a mirror can be selected explicitly.

## Data provenance

Image corpora are **not** in this repository.

| Corpus | Size | Source |
|---|---|---|
| TPDD | 52 MB | `TamAko783/TPDD_Honglin_CLS` (Hugging Face Hub) |
| TLD | 178 MB | `scripts/download_tld.py` with `data/tld_test_manifest.json` |
| PlantVillage tomato | 313 MB | public PlantVillage release |
| Field images (246) | 78 MB | from the authors on request |

Precomputed feature stores (approximately 2 GB) and the re-derived TPDD image set are available from the authors on request; the manuscript's Data Availability statement records this.

`scripts/dataset.py` expects:

```
data/tpdd/
  train/       <class_name>/*.jpg + labels.json   (1295)
  validation/  <class_name>/*.jpg + labels.json   ( 138)
  test/        <class_name>/*.jpg + labels.json   ( 138)
```

`labels.json` entries are `{"image": "<class>/<file>.jpg", "label": "<class>"}`. Set `TPDD_DATA_ROOT` if the corpus lives elsewhere.

The original low-resolution TPDD images were destroyed by an external process on 2026-09-28; the corpus was rebuilt from the public source at higher resolution. This shifted the fine-tuned ResNet full-data mean from 86.4% to 87.7% (+1.3 pp, Welch p=0.15, not significant). The manuscript discloses this in Appendix A.

## Dependencies and verification

Python 3.8.10. Pin the CUDA 12.1 wheel index before installing:

```bash
pip install -r requirements-lock.txt
md5sum -c MD5SUMS                 # 126 tracked data files
python3 scripts/audit_references.py  # re-check bibliography against registry metadata (offline cache)
```

Exact package versions are in `requirements-lock.txt`; MD5 checksums of all tracked `data/` files are in `MD5SUMS`.

## Citation

See `CITATION.cff` for structured metadata and the bibliography in `manuscript/probe-protocol.tex` for the full reference list.

## License

MIT — see `LICENSE`.
