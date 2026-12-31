"""P0.4 statistical rigor (CPU-only, deterministic).

Executes the parts of REVIVAL_PLAN §P0.4 that are fully computable from the
existing on-disk stores, and clearly reports the part that is NOT (the
fine-tune arm's best-epoch template control needs per-epoch curves / a GPU
re-run, so it is flagged pending and NOT folded into any claim decision).

Sub-tasks implemented
----------------------
(a) Seed-cluster bootstrap CI per margin (cluster = seed, the unit of the
    support draw; preserves the within-seed structure). This makes the
    hierarchical unit explicit and adds a non-parametric CI alongside the
    paired-t p-value. 10,000 resamples, percentile 95% CI, fixed seed.
(b) Probe-arm validation-template inflation delta:
    mean_s( test_acc_at_selected_C - test_acc_at_C1 ) per K per checkpoint,
    from results/probe_cgrid_15seeds_20261104.json (C selected on the shared
    138-image validation split). Reports how much C-selection inflates the
    frozen probe arm. The fine-tune arm's analogous best-epoch inflation is
    NOT computable from stored data -> reported as PENDING.
(c) Multiplicity restatement: restate the PRIMARY family as the six
    pre-specified frozen-probe contrasts (K in {1,5,10} x {DFN,LAION}),
    apply Holm-Bonferroni over those six, and report the two K=2
    bracket-closing contrasts SEPARATELY (own Holm over the two). Also
    recompute the full 16-contrast Holm for reference.

Sign convention: delta_pp > 0 = CLIP leads; < 0 = ResNet leads.
Deterministic: bootstrap seed fixed; t-test via scipy.

Outputs
-------
data/p04_statistical_rigor_YYYYMMDD.json   (machine-readable)
prints a human-readable summary to stdout.
"""

# === probe-protocol standard path header (layout v2; see scripts/README.md) ===
# Standardised so every entry point resolves flat cross-script imports
# (dataset, model_zoo, coop_experiment, arm_* modules, ...) and repo-root
# paths from any scripts/<category>/ directory, regardless of CWD.
import os as _pp_os, sys as _pp_sys
_PP_HERE = _pp_os.path.abspath(_pp_os.path.dirname(_pp_os.path.abspath(__file__)))
_PP_SCRIPTS = _pp_os.path.abspath(_pp_os.path.join(_PP_HERE, ".."))
for _pp_d in (_PP_SCRIPTS, _PP_HERE) + tuple(
        _pp_os.path.join(_PP_SCRIPTS, _pp_c) for _pp_c in
        ("common", "experiments", "analysis", "figures", "verify", "downloads")):
    if _pp_d not in _pp_sys.path:
        _pp_sys.path.insert(0, _pp_d)
# === end standard path header ===

import argparse
import datetime as _dt
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"

K_SHOTS = [1, 2, 5, 10]
BOOT_N = 10000
BOOT_SEED = 20261218
ALPHA = 0.05

# ---- per-seed accuracy stores (15 seeds each) ----
DFN_FROZEN = "clip_fewshot.json"
LAION_FROZEN = "laion_fewshot_canonical.json"
CLIP_FT = {
    (1, "dfn"): "p3b_clip_finetune_kshot_k1_dfn.json",
    (1, "laion"): "p3b_clip_finetune_kshot_k1_laion.json",
    (2, "dfn"): "p3b_clip_finetune_kshot_k2_dfn.json",
    (2, "laion"): "p3b_clip_finetune_kshot_k2_laion.json",
    (5, "dfn"): "p3c_clip_finetune_kshot_dfn.json",
    (5, "laion"): "p3b_clip_finetune_kshot.json",
    (10, "dfn"): "p3c_clip_finetune_kshot_dfn_k10.json",
    (10, "laion"): "p3b_clip_finetune_kshot_k10.json",
}
RESNET = {
    1: "p3b_resnet_kshot_matched_k1.json",
    2: "p3b_resnet_kshot_matched_k2.json",
    5: "p3b_resnet_kshot_matched.json",
    10: "p3b_resnet_kshot_matched_k10.json",
}
PROBE_CGRID = "probe_cgrid_15seeds_20261104.json"


def _load(p):
    return json.loads((DATA / p).read_text())


def frozen_accs(path, k):
    return np.asarray(_load(path)[f"K={k}"]["accs"], dtype=float)


def ft_accs(path):
    return np.asarray(_load(path)["stage2_final"]["accs"], dtype=float)


def resnet_accs(k):
    return np.asarray(_load(RESNET[k])["stage2_final"]["accs"], dtype=float)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (input: list aligned to names)."""
    m = len(pvals)
    order = np.argsort(pvals)              # indices that sort ascending
    sorted_p = np.sort(np.asarray(pvals, float))
    factors = np.arange(m, 0, -1)          # [m, m-1, ..., 1]
    raw_adj = sorted_p * factors
    # Holm: adj(i) = max_{j<=i} (m-j+1)*p_(j)  -> cumulative max
    adj_sorted = np.maximum.accumulate(raw_adj)
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    # map back to original order
    inv = np.empty(m, dtype=int)
    for new_pos, old_idx in enumerate(order):
        inv[old_idx] = new_pos
    return adj_sorted[inv]


def seed_cluster_boot_ci(diffs, n=BOOT_N, seed=BOOT_SEED, ci=0.95):
    """Cluster bootstrap: resample the SEEDS (the cluster) with replacement,
    preserving within-seed structure. Returns (mean, lo, hi) in the same
    units as `diffs` (fractions)."""
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    n_obs = diffs.size
    idx = rng.integers(0, n_obs, size=(n, n_obs))
    boot_means = diffs[idx].mean(axis=1)
    lo = np.percentile(boot_means, 100 * (1 - ci) / 2)
    hi = np.percentile(boot_means, 100 * (1 + ci) / 2)
    return float(diffs.mean()), float(lo), float(hi)


def contrast_margin(clip_accs, resnet_accs):
    """Per-seed paired differences (CLIP - ResNet), 15 seeds."""
    assert len(clip_accs) == len(resnet_accs) == 15
    d = np.asarray(clip_accs, float) - np.asarray(resnet_accs, float)
    t, p = stats.ttest_rel(d, np.zeros_like(d))  # two-sided paired t vs 0
    mean, lo, hi = seed_cluster_boot_ci(d)
    return {
        "delta_pp": round(float(d.mean() * 100), 3),
        "p_two_paired_t": float(p),
        "boot95_pp": [round(lo * 100, 3), round(hi * 100, 3)],
        "boot_mean_pp": round(mean * 100, 3),
        "n_seeds": int(d.size),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="output json path")
    args = ap.parse_args()
    today = _dt.date.today().strftime("%Y%m%d")
    out = Path(args.out) if args.out else DATA / f"p04_statistical_rigor_{today}.json"

    resnet = {k: resnet_accs(k) for k in K_SHOTS}

    # ---- build the 16 margins (8 frozen-probe + 8 fine-tuned) ----
    frozen = {}
    for k in K_SHOTS:
        frozen[(k, "dfn")] = contrast_margin(frozen_accs(DFN_FROZEN, k), resnet[k])
        frozen[(k, "laion")] = contrast_margin(frozen_accs(LAION_FROZEN, k), resnet[k])
    ft = {}
    for k in K_SHOTS:
        for cp in ("dfn", "laion"):
            ft[(k, cp)] = contrast_margin(ft_accs(CLIP_FT[(k, cp)]), resnet[k])

    def tag(k, cp):
        return f"K={k} {cp.upper()} " + {"dfn": "DFN-CLIP", "laion": "LAION-2B"}[cp]

    # ---- (c) multiplicity restatement ----
    # six pre-specified frozen-probe contrasts (K in {1,5,10} x 2 checkpoints)
    six = [(k, cp) for k in (1, 5, 10) for cp in ("dfn", "laion")]
    six_p = [frozen[t]["p_two_paired_t"] for t in six]
    six_adj = holm(six_p)
    six_rows = [
        {"name": "frozen " + tag(k, cp),
         "delta_pp": frozen[(k, cp)]["delta_pp"],
         "p_raw": six_p[i], "p_holm6": float(six_adj[i]),
         "survive6": bool(six_adj[i] < ALPHA)}
        for i, (k, cp) in enumerate(six)
    ]
    # two K=2 bracket-closing frozen contrasts, reported separately
    two = [(2, "dfn"), (2, "laion")]
    two_p = [frozen[t]["p_two_paired_t"] for t in two]
    two_adj = holm(two_p)
    two_rows = [
        {"name": "frozen K=2 " + ("DFN-CLIP" if cp == "dfn" else "LAION-2B"),
         "delta_pp": frozen[(2, cp)]["delta_pp"],
         "p_raw": two_p[i], "p_holm2": float(two_adj[i]),
         "survive2": bool(two_adj[i] < ALPHA)}
        for i, cp in enumerate(("dfn", "laion"))
    ]
    # full 16-contrast Holm (reference)
    all_t = [(k, cp, "frozen") for k in K_SHOTS for cp in ("dfn", "laion")] + \
            [(k, cp, "ft") for k in K_SHOTS for cp in ("dfn", "laion")]
    all_p = [ (frozen if s == "frozen" else ft)[(k, cp)]["p_two_paired_t"]
              for (k, cp, s) in all_t ]
    all_adj = holm(all_p)
    full16 = [
        {"name": s + " " + tag(k, cp),
         "delta_pp": (frozen if s == "frozen" else ft)[(k, cp)]["delta_pp"],
         "p_raw": all_p[i], "p_holm16": float(all_adj[i]),
         "survive16": bool(all_adj[i] < ALPHA)}
        for i, (k, cp, s) in enumerate(all_t)
    ]

    # ---- (b) probe-arm template inflation delta (from cgrid store) ----
    cgrid = _load(PROBE_CGRID)
    probe_inflation = {}
    for cp_key, cp in (("dfn", "dfn"), ("laion", "laion")):
        probe_inflation[cp] = {}
        for k in K_SHOTS:
            per_seed = cgrid[cp_key][f"K={k}"]["per_seed"]
            d = np.asarray(
                [s["test_acc_at_selected_C"] - s["test_acc_at_C1"] for s in per_seed],
                float)
            probe_inflation[cp][f"K={k}"] = {
                "n_seeds": int(d.size),
                "mean_inflation_pp": round(float(d.mean() * 100), 3),
                "min_pp": round(float(d.min() * 100), 3),
                "max_pp": round(float(d.max() * 100), 3),
            }

    result = {
        "description": "P0.4 statistical rigor (CPU-only subset). (a) seed-cluster bootstrap CIs; (b) probe-arm C-selection inflation delta (fine-tune arm best-epoch inflation PENDING GPU/per-epoch data); (c) multiplicity restatement (primary=6 pre-specified frozen, 2 K=2 bracket-closing separate, 16-contrast reference).",
        "date": today,
        "alpha": ALPHA,
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "cluster": "seed"},
        "sign_convention": "delta_pp>0 = CLIP leads; <0 = ResNet leads",
        "a_seed_cluster_bootstrap": {
            "frozen_probe": {f"{k}_{cp}": frozen[(k, cp)] for k in K_SHOTS for cp in ("dfn", "laion")},
            "fine_tuned": {f"{k}_{cp}": ft[(k, cp)] for k in K_SHOTS for cp in ("dfn", "laion")},
        },
        "b_probe_arm_template_inflation": {
            "status": "computed (probe arm). Fine-tune arm best-epoch inflation delta PENDING (needs per-epoch curves / GPU re-run).",
            "note": "inflation = mean over 15 seeds of (test acc at validation-selected C) - (test acc at default C=1), same support draws. Positive = C-selection on the shared 138-image validation split inflates the frozen probe arm.",
            "data": probe_inflation,
            "fine_tune_arm": {"status": "PENDING", "reason": "per-epoch validation/test curves not stored; disjoint-split best-epoch control requires a GPU re-run (Wave-3 class)"},
        },
        "c_multiplicity_restatement": {
            "primary_family": {"n": 6, "contrasts": six_rows},
            "bracket_closing_reported_separately": {"n": 2, "contrasts": two_rows},
            "reference_full16": {"n": 16, "contrasts": full16},
        },
        "claim_decision_status": {
            "applied": False,
            "reason": "P0.4 decision rule ('keep claim only if hierarchical CI, template-controlled, excludes 0') requires the fine-tune-arm template control (b), which is PENDING. (a) and (c) are reported as evidence; no final claim verdict is issued here.",
        },
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")

    # ---- human-readable summary ----
    print("=" * 72)
    print("P0.4 statistical rigor (CPU-only subset) — summary")
    print(f"output: {out}")
    print("=" * 72)
    print("\n[a] seed-cluster bootstrap 95% CI (pp) — frozen-probe margins:")
    for k in K_SHOTS:
        for cp in ("dfn", "laion"):
            m = frozen[(k, cp)]
            lo, hi = m["boot95_pp"]
            print(f"  {tag(k, cp):22s} Δ={m['delta_pp']:+7.2f}pp  boot95=[{lo:+.2f},{hi:+.2f}]  p_t={m['p_two_paired_t']:.2g}")
    print("\n[b] probe-arm C-selection inflation delta (pp; + = inflated by shared-val C-selection):")
    for cp in ("dfn", "laion"):
        for k in K_SHOTS:
            r = probe_inflation[cp][f"K={k}"]
            print(f"  {cp.upper():5s} K={k:<3d} mean={r['mean_inflation_pp']:+6.2f}  range=[{r['min_pp']:+.2f},{r['max_pp']:+.2f}]")
    print("  fine-tune arm best-epoch inflation: PENDING (GPU/per-epoch data)")
    print("\n[c] multiplicity restatement:")
    print("  PRIMARY (6 pre-specified frozen, Holm over 6):")
    for r in six_rows:
        print(f"    {r['name']:24s} p_raw={r['p_raw']:.2g}  p_holm6={r['p_holm6']:.2g}  {'SURVIVE' if r['survive6'] else 'drop'}")
    print("  BRACKET-CLOSING (2 K=2 frozen, separate Holm over 2):")
    for r in two_rows:
        print(f"    {r['name']:24s} p_raw={r['p_raw']:.2g}  p_holm2={r['p_holm2']:.2g}  {'SURVIVE' if r['survive2'] else 'drop'}")
    print("\n  claim decision rule: NOT applied (fine-tune-arm template control pending)")
    print("=" * 72)


if __name__ == "__main__":
    main()
