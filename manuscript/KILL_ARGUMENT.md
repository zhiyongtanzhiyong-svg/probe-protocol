# Kill Argument Report — run03 (post-action-2 source)

Fine-Tuning or Frozen Probes? A Matched-Search Comparison of CLIP and ResNet-18 for Tobacco Leaf-Disorder Classification

**Date**: 2026-11-29
**Run**: 03. Prior runs preserved in `.aris/traces/kill-argument/2026-11-29_run01/` and `_run02/`.
**Reviewer setup**: two fresh `general` subagents, zero prior context, no `send_input`. Runtime deviation: `spawn_agent` with selectable `gpt-5.5`/`xhigh` unavailable; recorded honestly, not fabricated.
**Attack agent**: ses_dd8c56e58ffelPgld1IyjuphqZ
**Adjudicator agent**: ses_dd8c42b47ffe7qfIze16J8m8f9
**Verdict**: WARN (`reason_code: partial_critical_or_repeated_major`) — computed from per-point counts by the skill, not self-graded.
**Audited hashes**: tex `539728c0f82a…`, pdf `d21fbf3833fa…` (post-action-2 source, in `KILL_ARGUMENT.json`).

## Net assessment

A senior area chair would find the attack substantively damaging but not fatal. The current text is unusually transparent: it concedes essentially every factual sub-claim (grid boundary, K=10 collapse, frozen-probe-only generalization, underpowered full data) and systematically narrows the claims to match. What survives is a single, narrow contribution — a seed-paired fine-tuned CLIP lead at K=1/2/5 on one 138-image test set, with the K≥5 evidence resting on an exploratory 15-config ResNet extension rather than the matched grid, and no cross-crop or full-data replication of the headline. Because every one of the six points is only partially answered, the paper survives the attack only in a much weaker form than its Abstract advertises; the "protocol-dependent ordering" is demonstrated narrowly, not broadly. The paper would likely be read as a careful, well-scoped negative/boundary result rather than the general ordering claim the title and Abstract currently imply.

## Attack memo (verbatim)

> **Reject.** The paper's only contribution — a "protocol-dependent ordering" in which fine-tuning flips CLIP ahead of ResNet-18 — is never shown under one like-for-like comparison; it is assembled from arms using incompatible baselines and dissolves under the paper's own controls. The headline claim (Abstract; Finding 1, line 70) is that fine-tuned CLIP "leads at K=1/2/5." But Limitation 10 concedes the winning ResNet configuration sits at its grid boundary with validation accuracy still rising (lines 671, 949) — exactly the "under-tuned baseline" defect the paper invokes to dismiss its own legacy result (lines 72, 350). Widen the learning-rate range and the K=10 LAION margin collapses to +2.6 pp, p=0.251, while the K≥5 margins become "upper bounds on the true gap" (line 358). Generalization then replicates a different experiment: RQ3(ii) claims the pattern "recurs on two further crops" (line 501), yet the matched fine-tuning arm carrying the tobacco claim is explicitly not replicated (Limitation 8, line 667); only the frozen-probe arm is, against a single-config ResNet (Tables 2–3, lines 457, 482), with the matched runs excluded for using another split (line 957) — and the paper itself shows this baseline choice flips the K=1 direction on tobacco (line 503). The remaining full-data pillar is below the detection limit on 138 images (lines 210–212, 411) and its CV folds are 80%-overlapping and "descriptive" (line 420). Remove the mismatched baselines and the advertised effect is ties and non-significant gaps on an underpowered test set. No such ordering is demonstrated.

## Adjudication (per-point, verbatim from Thread 2)

### Point P_1: "No single like-for-like comparison supports the headline"
**Attack claim**: The core ordering is never shown under one like-for-like comparison; it is assembled from arms with incompatible baselines and dissolves under the paper's own controls.
**Verdict**: partially_answered
**Evidence (or lack of)**: The paper does run a matched comparison: both backbones get the same 9-config grid, identical split and seed-paired support sets (`probe-protocol.tex:200`, `:311-313`), and the extended-LR control leaves 14/16 contrasts surviving (`:358`, `:70`). But it concedes the two grids are "not equally well tuned" (`:200`), and the extension is outside the matched budget. The like-for-like framing is weakened by the paper's own text.
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Present a single primary table where both backbones receive an identical, validated tuning budget and the headline contrast is reported on that one comparison only.

### Point P_2: "Winning ResNet at grid boundary = the under-tuning defect"
**Attack claim**: Limitation 10 concedes the winning ResNet sits at its grid boundary with validation accuracy still rising — the same under-tuned-baseline defect used to dismiss the legacy result.
**Verdict**: partially_answered
**Evidence (or lack of)**: The defect is conceded verbatim (`:671`, `:949` caption), and the paper invokes "under-tuned-baseline" for the legacy arm (`:72`, `:350`). Its mitigation is an exploratory extension showing K=1/2 winners unchanged and K=5 still significant (`:671`, `:358`). Effective for K=1/2, but K≥5 original margins become upper bounds — so the concession is real and only partly neutralized.
**Severity if unresolved**: major
**If unresolved, recommended fix**: Re-run the ResNet grid with the LR range extended as the *primary* protocol (not exploratory), and report the headline from that protocol alone.

### Point P_3: "Widening LR collapses K=10 and makes K≥5 upper bounds"
**Attack claim**: Widening the learning-rate range collapses the K=10 LAION margin to +2.6 pp (p=0.251) and turns K≥5 margins into upper bounds on the true gap.
**Verdict**: partially_answered
**Evidence (or lack of)**: The paper fully discloses this (`:358`: +2.6 pp, paired p=0.125, Holm p=0.251, CI [−0.5,+5.6]; "upper bounds on the true gap") and has narrowed the headline to K=1/2/5 (`:70`, `:678`: "we do not claim a lead at every K"). The narrowing is an intentional, sustainable scoping — the strongest all-K form does not survive, but a fresh significant K=5 extended-LR margin (+7.8/+9.0 pp) is reported (`:358`).
**Severity if unresolved**: major
**If unresolved, recommended fix**: State the K=10 result as "no demonstrated lead for LAION-2B" in the Abstract, and label K=5 as resting on a 15-config ResNet extension rather than the matched grid.

### Point P_4: "Generalization replicates a different experiment"
**Attack claim**: RQ3(ii) claims the pattern recurs on two crops, yet the matched fine-tuning arm carrying the tobacco claim is not replicated; only the frozen-probe arm is, against a single-config ResNet, with matched runs excluded and K=1 direction flipping.
**Verdict**: partially_answered
**Evidence (or lack of)**: Every element is conceded: Finding 3 (`:76`) and RQ3(ii) (`:501`) say "frozen-probe form only"; Limitation 8 (`:667`) says the arms "carrying the tobacco primary claim were not replicated"; tables use single-config ResNet (`:457`, `:482`); matched runs excluded for a different split with no matched CLIP fine-tune (`:957`); K=1 baseline-dependence shown (`:503`). Intentional scoping, transparent, and sustainable — the paper no longer claims full-protocol generalization — but the headline fine-tuned ordering has zero cross-crop replication.
**Severity if unresolved**: major
**If unresolved, recommended fix**: Retitle RQ3(ii) as a frozen-probe-only replication and state in the Abstract that the headline fine-tuned ordering was not tested outside tobacco.

### Point P_5: "Full-data pillar below detection limit; CV folds overlapping"
**Attack claim**: The remaining full-data pillar is below the detection limit on 138 images and its CV folds are 80%-overlapping and merely "descriptive."
**Verdict**: partially_answered
**Evidence (or lack of)**: Fully disclosed: both gaps "below the detection limit" (`:210`, `:212`), held-out p=0.060 with CI containing zero (`:411`), folds "≈80% shared" and p=0.002 "descriptive" (`:420`). The paper explicitly declines to rest any conclusion on full data (`:222`, `:678`), so the "pillar" framing is contradicted by the current text. Intentional scoping, sustainable, and factually honest — the limitations are real and openly stated.
**Severity if unresolved**: minor
**If unresolved, recommended fix**: Remove the full-data comparison from the Abstract/Finding 1 summary entirely, keeping it only in a clearly labelled robustness subsection.

### Point P_6: "Net effect is ties and non-significant gaps on an underpowered set"
**Attack claim**: Remove the mismatched baselines and the advertised effect reduces to ties and non-significant gaps on an underpowered test set; no ordering is demonstrated.
**Verdict**: partially_answered
**Evidence (or lack of)**: The paper reports specific significant, seed-paired contrasts that survive the extension aimed at the mismatch critique (`:358`: 14/16 survivors; K=5 +7.8/+9.0 Holm-significant; K=10 DFN +8.5 Holm) and notes these exceed the ~2.1 pp seed-level detection limit (`:212`), refuting a blanket "all ties" claim. But several contrasts are genuine ties under matched/legacy baselines (`:72`, `:350`), and the cross-crop and full-data supports collapse (P_4, P_5).
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Restrict the advertised effect to the two or three contrasts that remain significant under the conservative extended-LR control, and report their exact test-set effect sizes and CIs in the Abstract.

## Summary

Total rejection points: 6
- answered_by_current_text: 0
- partially_answered: 6
- still_unresolved: 0

## Top action items

1. Re-anchor the Abstract and Finding 1 on the conservative extended-LR control alone — report only the contrasts that remain Holm-significant (K=1/2/5, DFN K=10), with exact effect sizes/CIs, and drop "leads at K=1/2/5" as an unqualified headline.
2. Explicitly state, in the Abstract and RQ3(ii), that the matched fine-tuning arm was not replicated cross-crop and that generalization is frozen-probe-only against a single-config baseline — so the headline ordering is asserted for one tobacco test set.
3. Remove full-data evidence from the load-bearing summary (it is below detection limit and descriptively overlapping-fold), and present it solely as a scoped robustness check with no deployment or ordering inference.

## Recommendation

Detect-only: no paper files modified by this run. The attack is substantively damaging but not fatal — every factual sub-claim is already conceded in the source and the paper systematically narrows claims to match. What survives is a narrow, single-crop, seed-paired effect resting on a post-hoc extended-LR control; the paper is best read as a careful boundary result, not the general ordering claim the title/abstract imply. All three action items are writing-level reframings (no new experiments); the research-level items (budget-matched arm, cross-crop fine-tune replication) remain out of scope as previously assessed. The rights gate has been closed: the researcher does not redistribute the
images, the public HF dataset is cited with attribution, and its terms
explicitly permit non-commercial academic research — no permission is required.
Only the revision-SHA pin (bookkeeping) and the internal grouped-split rebuild
remain.

## Verdict derivation (skill-computed, not adjudicator-graded)

Counts: answered=0, partially=6 (P1 critical, P6 critical, P2/P3/P4 major, P5 minor), unresolved=0. Ordered mapping: `FAIL/unresolved_critical` not triggered (0 unresolved); `WARN/unresolved_major_or_minor` not triggered (0 unresolved); `WARN/partial_critical_or_repeated_major` triggered (2 partial at critical and ≥2 partial at major) → **WARN**. PASS rows require 0 partials — not satisfied.
