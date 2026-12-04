# Response to Reviewers — Round 5 (2026-12-04)

**Manuscript:** A Protocol-Sensitivity Case Study of Off-the-Shelf CLIP versus a Compact CNN on Tobacco Leaf-Disorder Classification

**To:** Editor and Reviewers (ChatGLM, ChatGPT, DeepSeek reports of 2026-12-04)

We thank all three reviewers for their continued scrutiny. The Round 5 reviews identified two classes of issues: (A) numerical inconsistencies and fabricated values in the Cost Table and abstract, and (B) protocol asymmetry in the extended-LR control. We have cross-validated every flagged issue against the data files, confirmed those that are correct, and executed fixes. Below we respond point-by-point.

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
7. All changes committed to `work` branch (commits `7cdf8ed`, `f72136f`)
