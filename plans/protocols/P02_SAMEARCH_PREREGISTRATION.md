# P0.2 — Pre-registration: same-architecture pretraining controls (CLIP vs supervised, matched budget)

**Status:** PRE-REGISTERED (committed before any GPU time is spent). Edits after the first
run require an amendment entry in the §0 amendment log with the reason.

**Date:** 2026-12-13
**Motivation:** REVIVAL_PLAN P0.2 / KILL_ARGUMENT run03 P_1: the M2/M13 factorial has no
cross-architecture CNN arm, so "scale + pretraining separate fine-tuned CLIP from
fine-tuned ResNet-18" is currently an *inference* from the direct `tab:main` contrast, not a
within-design measurement. The "protocol, not backbone" objection rests on this.
This experiment adds same-architecture pairs that isolate the pretraining objective on both
the CNN side and the ViT side, under the identical P3b matched-budget protocol.

## 0. Amendment log

- **A2 (2026-12-13, pre-run, wave4 breadth arms specified).**
  The D4 breadth arms are now concretized (scripts/arm_{convnext_base,convnext_large,swin_b,efficientnet_v2_s}_kshot.py,
  torchvision IN-1k, full FT, K=1/2/5/10, identical P3b protocol via ft_common):
  * convnext_base (89M) + swin_b (88M) → GPU0 queue; convnext_large (198M) + efficientnet_v2_s (22M) → GPU1 queue,
    after wave3 (grouped HPO).
  * Grids: convnext_*/efficientnet_v2_s use the repo CNN convention [3e-4, 1e-3, 3e-3] (same as in_rn50);
    swin_b uses the repo supervised-ViT convention [1e-5, 3e-5, 1e-4] (same as the vit_l_16 supervised arm).
    Equal-size (9) fairness contract holds; per-family LR values are a recorded convention, not a deviation.
  * Head structure (torchvision 0.15.2, verified): convnext classifier =
    Sequential(LayerNorm2d, Flatten, Linear) receiving 4-D input → replace ONLY the final Linear, keep the
    rest, and filter the head by exact parameter names (LayerNorm2d stays in the trained body);
    swin head = `m.head` (Linear); efficientnet_v2_s classifier in-dim = 1280 (asserted at build).
  * These arms are breadth/context for the strong-CNN family ("baseline-dependent" finding); they are NOT
    part of the C1/C2 pretraining contrasts and are not required by the pre-registered decision rules R1–R5.
- **A1 (2026-12-13, post-canary observation, no behaviour change).**
  (i) open_clip warns that the `openai` RN50 weights were trained with QuickGELU while the
  default `RN50` config uses plain GELU. This matches the repo-wide convention already used
  by all existing CLIP arms (`ViT-L-14`/`ViT-B-32` via `create_model_and_transforms` default
  config, incl. the M2 factorial and P3b rows), so the C1 pair stays internally consistent
  (both arms, both sides of every contrast, on the same host and config family). Recorded as
  a caveat, not changed.
  (ii) torch 2.0.1 (this host) emits a benign `lr_scheduler.step() before optimizer.step()`
  heuristic warning under `GradScaler.step`; the scheduler is stepped exactly once per epoch
  after the training steps, as prescribed by P3b §2 ("CosineAnnealingLR stepped once per
  epoch") and as implemented by all existing repo runners. No deviation.

## 1. Arms (4 cells, K ∈ {1,2,5,10} each)

| Arm (script) | Backbone | Pretraining | Side | Grid (LR × epochs, size 9) |
|---|---|---|---|---|
| `arm_clip_rn50_kshot.py` | open_clip RN50 (`openai`) | contrastive (OpenAI CLIP, 384-img net) | contrastive | [5e-6, 2e-5, 5e-5] × [30, 100, 300] |
| `arm_in_rn50_kshot.py` | torchvision `resnet50` IMAGENET1K_V1 | supervised (ImageNet-1k) | supervised | [3e-4, 1e-3, 3e-3] × [30, 100, 300] |
| `arm_clip_vitb16_kshot.py` | open_clip ViT-B-16 (`laion2b_s34b_b88k`) | contrastive (LAION-2B family) | contrastive | [5e-6, 2e-5, 5e-5] × [30, 100, 300] |
| `arm_in_vitb16_kshot.py` | torchvision `vit_b_16` IMAGENET1K_V1 | supervised (ImageNet-1k) | supervised | [1e-5, 3e-5, 1e-4] × [30, 100, 300] |

**Contrasts of interest (seed-paired, per K):**
- **C1 (CNN-side pretraining objective):** `clip_rn50` − `in_rn50` — same ResNet-50
  architecture, only the pretraining objective differs.
- **C2 (ViT-side pretraining objective):** `clip_vitb16` − `in_vitb16` — same /16-patch ViT-B
  architecture (patch confound removed vs the M2 ViT-L/16-vs-/14 arm), only the pretraining
  objective differs.

**Deviations from the REVIVAL_PLAN text (recorded, not silent):**
- D1: plan said "IN-21k ViT-B/16"; we use torchvision `vit_b_16` IMAGENET1K_V1 to stay on the
  identical stack/weights convention already used by the repo's existing supervised arm
  (torchvision `vit_l_16` IMAGENET1K_V1) and by the ResNet arms (IN-1k). The objective axis
  (contrastive vs supervised) is unaffected; dataset scale (1k vs 21k) is a documented
  secondary difference.
- D2: open_clip has no LAION-2B tag for RN50 (tags: openai / yfcc15m / cc12m); `openai` RN50
  is used as the canonical contrastive CLIP-RN50. This means the CNN-side pair is
  *objective + pretraining-data* rather than objective-only; recorded as a caveat.
- D3: grids are per-family (contrastive arms use the CLIP LR grid, supervised arms use the
  supervised LR grid) — identical to the existing M2 factorial arms; the fairness contract is
  equal grid SIZE (9) and equal protocol, not equal LR values.
- D4: family-breadth arms from the plan (ConvNeXt-B/L, Swin-B, EfficientNetV2-S) are deferred
  to a second wave; they are "breadth", not load-bearing for C1/C2.

## 2. Protocol (inherited, not re-specified)

Identical to P3b via `scripts/ft_common.py` (run08/09 history):
- Support draw `kshot_subset_idx(y, K, seed+500)`, asserted index-identical to
  `paired_kshot_a4.KShotSubset` at run time (abort on mismatch).
- Stage 1: 9 configs × seeds {0,1,2}, selected on the 138-image VALIDATION split only.
- Stage 2: winner re-run from scratch, 15 seeds (0..14), test evaluated exactly once at
  best-val epoch.
- AdamW, wd 0.01 (backbone), head LR 1e-3 (wd 0), CosineAnnealingLR per epoch, AMP,
  grad-clip 1.0, batch 32 (capped at support size), VAL_EVERY=10.
- Full fine-tune of the image encoder + linear 16-class head; independent-seed guard
  (backbone restored to pretrained init before every seed; `best_val` monotonicity recorded).
- Resumable: per-run checkpoints under `data/.ckpt_<arm>_k<K>.json`.

Outputs: `data/<arm>_kshot_k<K>.json` for `<arm>` ∈ {`clip_rn50_openai`, `in_rn50`,
`clip_vitb16_laion`, `in_vitb16`} and K ∈ {1,2,5,10}.

## 3. Decision rules (pre-specified)

- **R1 (objective, CNN side):** if C1's seed-paired 95% CI (bootstrap over the 15 shared
  support draws) excludes 0 at any K, the pretraining objective is a *measured* separator on
  the CNN side at that K; the manuscript's "scale/pretraining" inference can be upgraded to a
  same-architecture measurement for that K.
- **R2 (objective, ViT side):** same rule for C2.
- **R3 (tie):** if a K's CI spans 0, report as underpowered tie (138 test images), NOT as a
  demonstrated null (consistent with Limitation 12).
- **R4 (direction reversal):** if C1 or C2 is significantly *negative* (supervised beats
  contrastive) at any K, the "pretraining objective favors CLIP" reading is falsified at that
  K; the manuscript attribution must be demoted/rewritten accordingly. No post-hoc re-reading.
- **R5 (consistency):** all 16 arm-K cells must complete (8 arms×K… 4 arms × 4 K) before any
  manuscript claim referencing P0.2 is added; a partially complete grid is reported only as
  exploratory.

## 4. Environment & cost

- Hardware: 2× Tesla T4 (15 GB), CUDA 13.0 driver, torch 2.0.1+cu117 (this host), Python 3.8.10.
  The M2 arms ran on an RTX 4070 Ti; T4 is slower — absolute wall-clock will differ, but each
  arm is internally consistent, and cross-architecture comparisons use the *same* host within
  the same wave (T4-to-T4 comparability), with host recorded in every JSON.
- Chain A (GPU0): clip_rn50 → in_rn50, K=1→2→5→10.
- Chain B (GPU1): clip_vitb16 → in_vitb16, K=1→2→5→10.
- Est. 3–6 h per arm-K cell on T4; full wave ≈ 1.5–2.5 days wall.
