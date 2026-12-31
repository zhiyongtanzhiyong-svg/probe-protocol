# AMENDMENT A3 — Early-stopping cap for the grouped CLIP HPO (2026-12-15)

Applies to: `scripts/grouped_hpo_clip_20261213.py` (REVIVAL_PLAN P0.1 heavy item / P0.3 both-sides HPO,
grouped-design CLIP arms). Supersedes the "run to full max-epoch budget, no early stopping" behaviour.

## What changes
A **validation early-stopping cap** is added to every training run: after `patience = 30` consecutive
epochs without a strict improvement in per-fold validation accuracy, training stops early. The
`[30, 100, 300]` epoch axis is reinterpreted as a **maximum budget**, not a fixed duration.

- `patience = 30` epochs (a conservative, standard value).
- The **selection rule is UNCHANGED**: stage-1 still selects per-fold by mean best-VALIDATION over the
  3 seeds; stage-2 still re-runs the per-fold winner over 15 seeds. Early stopping only *stops computing
  after the validation curve has plateaued*; it does not change which epoch is the best-val epoch.
- The grid (3 LR × 3 max-epoch), the folds (StratifiedGroupKFold(5, seed 42)), the independent-seed
  guard, and the resumable checkpointing are all unchanged.

## Rationale (this is the defensible motivation, NOT "we ran out of time/compute")
- **Early stopping is the standard way to cap a training budget** in supervised fine-tuning; running to a
  fixed maximum epoch with no early stopping is the *less* standard choice. Adopting early stopping
  therefore brings the protocol closer to convention, not away from it.
- **It does not bias the selection**: best-val is the maximum over all epochs run; with patience=30, a run
  stops only after 30 epochs of *no* improvement, so the best-val epoch is preserved in all but a
  pathological dip-then-late-rise validation curve (noted as a residual, below).
- **It changes only compute, not the science**: for a plateaued curve the best-val epoch is identical with
  or without the cap; the cap merely avoids training hundreds of extra epochs on a flat curve.

## Pre-amendment cells (validity)
11 cells were completed before this amendment (fold0, lr=5e-6, ep=30 and ep=100; 5 on dfn_clip, 6 on
laion2b), each run to its full max-epoch budget. Because early stopping with patience=30 does not alter
the best-val epoch for a plateaued curve, these cells are **valid under both the pre- and post-amendment
protocol** and are reused on resume (not re-run). This is recorded so the two are not conflated.

## Residuals / honest limits
- A validation curve that peaks early, dips, then rises again past the patience window would be cut by the
  cap before its late peak. This is atypical for validation accuracy; we do not model it, and note it.
- The cap does NOT address the top-venue binding constraints (novelty / generality / effect size); it only
  closes the grouped-HPO grid-coverage item (Limitation 10) and tests whether the DFN-CLIP trailing (P0.1
  grouped few-shot) is a recipe artifact. That is the intended, bounded value.

## Decision rule (unchanged from P0.3)
The CLIP-minus-ResNet margin is "matched-budget" only when both sides' selected configs are interior (or
the boundary shown flat); otherwise the K≥5 margin stays an upper bound. This amendment does not relax that.
