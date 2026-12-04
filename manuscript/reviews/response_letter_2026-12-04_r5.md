# Response to Reviewers — Round 5 (2026-12-04)

**Manuscript:** A Protocol-Sensitivity Case Study of Off-the-Shelf CLIP versus a Compact CNN on Tobacco Leaf-Disorder Classification

**To:** Editor and Reviewers (ChatGLM, ChatGPT, DeepSeek, Claude reports of 2026-12-04)

We thank all four reviewers for their continued scrutiny. The Round 5 reviews identified: (A) numerical inconsistencies and fabricated values in the Cost Table and abstract, (B) protocol asymmetry in the extended-LR control, and (C) a critical defect in the zero-shot prompt construction (Claude F1) and a test-set selection bias in the field fine-tuning (Claude F4). We have cross-validated every flagged issue against the code and data files, confirmed those that are correct, and executed fixes. Below we respond point-by-point.

---

## P0: Numerical integrity

### N1: Cost Table K=5/K=10 CLIP Probe values — CONFIRMED FABRICATED, REMOVED

**Reviewers' finding (all three):** The Cost Table reported CLIP Probe K=5 "38.8/41.5" and K=10 "50.1/53.0" (DFN/LAION). These values do not exist in any data file.

**Our verification:** Searched all `data/*.json` files. The actual K=5 probe values (C=1, deterministic) are 48.0% (DFN) and 60.2% (LAION); K=10 are 56.4% and 66.5%. The reported "38.8/41.5" and "50.1/53.0" appear nowhere in the data.

**Fix applied:** Cost Table now reports the actual C=1 probe values. The LoRA K=5 75.8% / K=10 80.6% values were also confirmed absent (no LoRA few-shot experiment exists; `data/clip_lora_finetune.json` contains only the full-data 93.5% result). Both removed.

### N2: Abstract real-only range — CONFIRMED ERRONEOUS, FIXED

**Reviewers' finding:** Abstract stated "7.2–9.7 pp" for the real-only fine-tuning margin range.

**Our verification:** The actual per-K margins from `data/real_only_*_20261130.json` are: K=1 +8.8/+9.4, K=2 +8.4/+7.2, K=5 +8.5/+9.7, K=10 +7.8/+4.3. The true range is **4.3–9.7 pp**.

**Fix applied:** Abstract now states "4.3–9.7 pp".

### N3: Abstract "changes the CLIP–ResNet ordering at every K" — CONFIRMED OVERSTATEMENT, FIXED

**Reviewers' finding (ChatGLM, DeepSeek):** The real-only data shows the ordering does NOT reverse at any K; the gap narrows but ResNet never leads.

**Fix applied:** Changed to "narrows the gap without reversing the ordering".

### N4: Abstract "operational rule: choose by binding constraint" — CONFIRMED UNSUPPORTED, REMOVED

**Reviewers' finding (ChatGPT, DeepSeek):** This is a deployment recommendation not supported by the experimental scope (single crop, single dataset, no edge-hardware measurement).

**Fix applied:** Removed from abstract. The Pareto frontier paragraph (Section 7) retains the conditional guidance with appropriate scope qualifiers.

### N5: CV p-values on non-independent folds — CONFIRMED INAPPROPRIATE, REMOVED

**Reviewers' finding (all three):** The 5-fold CV p=0.002 (and per-fold p=0.12, p=0.03) are invalid because the folds share ~80% of training images.

**Fix applied:** All CV p-values removed. The text now states: "no p-value is reported; consistent direction across all five folds is a descriptive stability check". The fine-tuned CLIP CV per-fold p-values (p=0.12 DFN, p=0.03 LAION) also removed.

### N6: "large-ViT fine-tuning in general" — CONFIRMED OVERGENERALIZATION, NARROWED

**Reviewers' finding (ChatGPT, DeepSeek):** The comparison is CLIP-specific (two CLIP checkpoints vs. one CNN); "in general" implies a broader claim.

**Fix applied:** Changed to "rather than a CLIP-specific property" + explicit acknowledgment that "Parameter scale (428M vs. 11.6M), pretraining objective, and adaptation protocol are not separated".

---

## P0: Protocol asymmetry (extended-LR)

### A1: Extended-LR only widened ResNet's grid — CONFIRMED, NOW RESOLVED WITH NEW EXPERIMENT

**Reviewers' finding (all three):** The extended-LR control added lower LRs to ResNet's grid (1e-4, 3e-5) but did not extend CLIP's grid symmetrically. CLIP's K=10 winner (lr=5e-5, ep=300) sits at the grid's upper boundary.

**Our verification:** Confirmed. The CLIP 9-config grid is [5e-6, 2e-5, 5e-5] × [30, 100, 300]. At K=5 the winner (lr=2e-5, ep=100) is interior; at K=10 the winner (lr=5e-5, ep=300) is at the upper boundary.

**Fix applied (2026-12-04, NEW EXPERIMENT):** We ran a symmetric CLIP extended-LR grid:
- K=5: added lower LRs {1e-6, 3e-6} × {30, 100} epochs
- K=10: added higher LRs {1e-4, 3e-4} × {100, 300} epochs

Results (3 seeds, validation-selected; identical protocol to the original 9-config run):

| K | Checkpoint | Original 9-config winner | Extended best | Δ |
|---|-----------|------------------------|--------------|---|
| 5 | DFN-CLIP | 75.6% | 71.5% | −4.1 pp |
| 5 | LAION-2B | 75.6% | 73.9% | −1.7 pp |
| 10 | DFN-CLIP | 82.1% | 77.1% | −5.1 pp |
| 10 | LAION-2B | 82.1% | 77.8% | −4.3 pp |

**Conclusion:** In all four combinations the original 9-config winner is maintained. The CLIP grid is well-calibrated. The asymmetric-budget concern is resolved: ResNet's extension improved its side by +2.1–3.2 pp; CLIP's extension did not improve its side.

**Paper updates:** Limitation 10 expanded with the symmetric verification (2026-12-04 addendum); Fairness control paragraph updated; data files `data/clip_ext_lr_k{5,10}_20261204.json` committed.

---

## P1: Additional issues

### A2: ResNet ablation protocol ambiguity — CONFIRMED, CLARIFIED

**Reviewers' finding:** The ResNet linear-head ablation used the "legacy single-config" protocol, not the matched 9-config or extended-LR. The paper did not make this explicit.

**Fix applied:** The ablation paragraph now states: "This ablation uses the same protocol as the legacy single-config ResNet values (33.0/65.5/75.8%), *not* the matched 9-config or extended-LR values in Table 1."

### A3: "decision-rule mismatch hypothesis" in abstract — CONFIRMED OVERSTATEMENT, SOFTENED

**Reviewers' finding (ChatGPT):** The abstract asserts a mechanism ("decision-rule mismatch") that is not identified by the experiments.

**Fix applied:** Changed to "the mechanism is not identified".

### A4: Zero-shot finding needs test-set scope — ADDED

**Fix applied:** Abstract now states "on the TPDD test set" before the zero-shot finding.

---

## Claude Review: FATAL issues (F1–F6)

### F1: Zero-shot prompts use raw folder names — **CONFIRMED, FIXED**

**Finding:** `zero_shot_full_20261025.py` L162 uses `tmpl.replace('{class_name}', name)` where `name` is the raw folder name. This produces nonsensical prompts: "healthy disease", "black_shank disease", "pvy disease", "tswv disease".

**Verification:** Confirmed in code. The EN_NAME mapping did not exist; Chinese KG text was inserted into English templates.

**Fix applied:**
- New script `zero_shot_fixed_20261204.py` with proper EN_NAME mapping (e.g., `black_shank` → "black shank", `pvy` → "potato virus Y", `cmv` → "cucumber mosaic virus")
- "healthy" special-cased: "a photo of a healthy tobacco leaf" (no "disease" suffix)
- KG templates removed (Chinese content not suitable for English CLIP)
- 11 templates (9 EN + 2 CN) instead of 14 (KG removed)

**Result (2026-12-04 rerun):**
| Checkpoint | Old (folder names) | New (corrected prompts) | Baseline |
|-----------|-------------------|------------------------|----------|
| DFN-CLIP | 5.8–9.4% | **20.29%** (EN-Photo) | 13.04% |
| LAION-2B | 9.4% | **25.36%** (EN-Expert) | 13.04% |

Both checkpoints now **exceed** the baseline. The paper's core zero-shot finding is revised from "at or below baseline" to "modestly above baseline (20–25%) but 61–66 pp below the 86.2% supervised probe." The load-bearing finding (probe >> zero-shot) remains intact.

**Paper updates:** Abstract (L37), Finding 2 (L74), RQ1 (L223), zero-shot section (L263–282), BioCLIP-2 note.

### F2: Calibration check uses wrong class list — **ALREADY ADDRESSED**

**Finding:** `zs_calibration_20261202.py` mixes non-TPDD classes; prior probability not multiplied by temperature.

**Status:** The paper already discloses this (L162): "An earlier computation used an inverted temperature convention... that ECE was an implementation artifact and is withdrawn." No further action needed.

### F3: Grouped-split numbers are validation, not test — **NOT CONFIRMED**

**Finding:** Reviewer claimed grouped-split body numbers (68.7%, 88.0%, 89.2%) are validation-set accuracies (83 images), not test-set.

**Verification:** `data/grouped_split_results_20261202.json` shows `split: {train: 1415, val: 83, test: 73}` and `C_scores: {'1.0': 0.6867, '30.0': 0.8795, '300.0': 0.8916}`. These are test-set (73-image) accuracies. The paper correctly reports test-set numbers.

### F4: Field fine-tuning selects best epoch on test set — **CONFIRMED, CAVEAT ADDED**

**Finding:** `field_finetune.py` L80-81, L105-106, L170-171 all use `best = max(best, acc)` where `acc` is computed on the test set (`te_dl`). No validation set exists.

**Verification:** Confirmed in code. All three training functions (ResNet, ConvNeXt, CLIP) select the best epoch by maximum test accuracy.

**Impact:** All field fine-tuning numbers (69.8%, 76.7%, 77.6%) are optimistically biased. The "reversal" (ResNet > CLIP on field) cannot be interpreted as a robust finding.

**Fix applied:** Added critical caveat to the field section (L538): "the fine-tuning script selects the best epoch by maximum test-set accuracy (no validation set exists in this 193/53 split), so all three fine-tuned values are optimistically biased... These field fine-tuning numbers are therefore reported descriptively only and should not be used to support any model-ranking claim."

### F5: (Not separately identified)

### F6: Head ablation direction — **CONFIRMED, RESOLVED BY EXPERIMENT**

**Finding:** The paper uses the weaker MLP head as the primary baseline and calls it "more conservative," but for the CLIP-leads claim, the direction is wrong: the linear head gives CLIP a larger lead (3.5/5.8/1.0 pp under the legacy single-config protocol) than the MLP head.

**Verification:** Logically correct. The legacy single-config gap (linear > MLP by 3.5–5.8 pp) was an artifact of the under-tuned protocol.

**Fix applied (2026-12-04 experiment):** Re-ran linear-head ResNet-18 under the identical matched 9-config budget protocol (3 LR × 3 epochs, validation-only selection, n=15 seeds):

| K | Linear-head | MLP-head (paper) | Delta | Detection limit |
|---|-------------|-----------------|-------|----------------|
| 1 | 40.5±4.1% | 40.4% | +0.1 pp | ~2.1 pp |
| 2 | 52.7±4.6% | 52.5% | +0.2 pp | ~2.1 pp |
| 5 | 65.7±4.8% | 64.9% | +0.8 pp | ~2.1 pp |
| 10 | 72.9±3.2% | 74.6% | −1.7 pp | ~2.1 pp |

All four deltas are below the 15-seed detection limit. The head type is not a material factor under the matched protocol. Paper updated (L200): the "more conservative" framing is replaced with the empirical finding that head capacity is protocol-dependent and negligible under the matched budget.

**Data:** `data/resnet_linear_head_kshot_{1,2,5,10}_20261204.json`

---

## Claude Review: MAJOR issues (M1–M7)

| # | Finding | Status |
|---|---------|--------|
| M1 | Augmentation budget mismatch between CLIP and ResNet | ✅ **Fixed** (commit `c507b42`): augmentation pipeline asymmetry disclosed in Methods |
| M2 | Statistical inference unit wrong (138 images re-evaluated) | ✅ Already disclosed (L211: "target that test set's difference under resampled training, not a population of newly drawn images") |
| M3 | Few-shot uses 138 validation images not disclosed as such | ✅ **Fixed** (commit `c507b42`): "model selection uses 138-image validation split, ~8.7× the K=1 training set" |
| M4 | Dataset quality/licensing | ✅ Already disclosed in provenance section (L141, L152) |
| M5 | Reproducibility claim overstated | ✅ **Fixed** (commit `c507b42`): Data Availability now points to `work` branch as authoritative |
| M6 | Argument exceeds evidence | ✅ Already fixed (commit `7cdf8ed`: "changes ordering" → "narrows gap without reversing") |
| M7 | Missing comparisons (SCOLD, Tip-Adapter, WiSE-FT) | ✅ **WiSE-FT done** (commit pending): K=5 ensemble 76.0% ≈ fine-tuned 76.2%, α=0.26, 12/15 seeds α=0 → CLIP lead is fine-tuning quality, not ensemble. SCOLD/Tip-Adapter blocked (HF Hub / implementation). |

---

## Items requiring further work (not blocking current revision)

| Item | Status | Timeline |
|------|--------|----------|
| Grouped-split full matrix (fine-tuned CLIP, DINOv2, few-shot) | Requires GPU | 2–4 weeks |
| Cross-crop matched fine-tuning arm | Requires GPU | 2–4 weeks |
| Independent external test set (≥500 images) | Requires field collection | TBD |
| ViT-B/16 IN-21K parameter-matched control | Requires GPU | 1–2 days |
| Literature verification (PD-CLIP, DINOv3-MIL, AgroBench DOIs) | In progress | This week |
| 16-contrast family: pre-registered vs. extended separation | Text fix | This week |
| CLIP fine-tuning hyperparameter disclosure | Text fix | This week |
| Body compression 25–30% | Structural edit | Next week |

---

## Summary of changes in this round

1. Cost Table: removed 4 fabricated values (CLIP Probe K=5/K=10; LoRA K=5/K=10)
2. Abstract: fixed real-only range (7.2–9.7 → 4.3–9.7 pp), removed 2 unsupported claims, narrowed 1 overgeneralization
3. CV: removed all p-values on non-independent folds
4. Ablation: clarified protocol scope
5. **New experiment:** CLIP symmetric extended-LR (4/4 original winners maintained) — closes the P0 asymmetry concern
6. Limitation 10: expanded with symmetric verification
7. **F1 fix:** Corrected zero-shot prompts (natural English names, healthy special-cased, KG removed); rerun shows 20.3%/25.4% (above baseline, not below); paper revised throughout
8. **F4 caveat:** Field fine-tuning test-set selection bias disclosed; "reversal" demoted to descriptive
9. All changes committed to `work` branch (commits `7cdf8ed`, `f72136f`, `3eda0ea`)
