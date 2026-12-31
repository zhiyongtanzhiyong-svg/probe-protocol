#!/usr/bin/env python3
"""M2/M13 confound-resolving factorial — seed-paired 15-seed mean diff + bootstrap 95% CI.

Implements the pre-committed decision rule in
plans/protocols/M2_M13_FACTORIAL_PREREGISTRATION.md §6:
  - For each isolation axis (scale / pretraining / protocol), report the seed-paired
    15-seed mean difference + bootstrap 95% CI over the 15 shared support draws.
  - CI spanning 0 -> report as a TIE / underpowered (138-image test, 4 singleton classes),
    not a resolution (P3b Branch-C discipline).

Bootstrap = cluster (seed-level) bootstrap: resample the 15 seeds with replacement,
recompute the mean paired difference, take the 2.5/97.5 percentiles. This is the
correct level of resampling because the 15 test scores within an arm are not
independent (shared 138-image test set + shared support draw per seed).

Every arm uses the same support draw: coop_experiment.kshot_subset_idx(y, K, seed+500)
(P3b §3), so a given seed s corresponds to the SAME K-images-per-class support across
all arms -> the per-seed pairing is valid by construction.

Direction convention: positive diff = the FIRST-named arm in the axis is better.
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
import json
import os
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), "..", "..")  # layout v2: this file lives in scripts/analysis/
RESULTS = os.path.join(BASE, "results")
RNG_SEED = 20261208
N_BOOT = 10000


def per_seed_ft(path):
    """Extract 15 per-seed test accs (aligned to seeds 0..14) from a full-FT arm JSON."""
    d = json.load(open(os.path.join(RESULTS, path)))
    ps = d["stage2_final"]["per_seed"]
    arr = {p["seed"]: p["test"] for p in ps}
    return np.array([arr[s] for s in range(15)]), d


def per_seed_lpft(K):
    """Extract 15 per-seed test accs (seed 0..14) from the corrected 11-template
    LP++ laion2b LP-FT run. The archived lp_plus_plus.json uses the superseded
    14-template text branch and is retained only as the S3 paired reference;
    the corrected values (lp_plus_plus_fixed_20261224.json) are primary."""
    d = json.load(open(os.path.join(RESULTS, "lp_plus_plus_fixed_20261224.json")))
    accs = d["checkpoints"]["laion2b"]["K=%d" % K]["lp_pp"]["accs"]
    assert len(accs) == 15, "expected 15 seeds, got %d" % len(accs)
    return np.array(accs), d


# Arm -> {K: per-seed test accs (15,)}
ARM_FILES = {
    "ViT-L/14 CLIP FT": {  # p3b reference (contrastive, 304M, full-FT)
        1: "p3b_clip_finetune_kshot_k1_laion.json",
        2: "p3b_clip_finetune_kshot_k2_laion.json",
        5: "p3b_clip_finetune_kshot.json",
        10: "p3b_clip_finetune_kshot_k10.json",
    },
    "ViT-B/32 CLIP FT": {  # new (contrastive, 150M, full-FT)
        K: "clip_vitb32_laion_kshot_k%d.json" % K for K in (1, 2, 5, 10)
    },
    "ViT-L/16 sup FT": {  # new (supervised ImageNet, 102M, full-FT)
        K: "vitl_supervised_kshot_k%d.json" % K for K in (1, 2, 5, 10)
    },
}


def load_all():
    arms = {}
    for name, files in ARM_FILES.items():
        arms[name] = {}
        for K, fn in files.items():
            path = os.path.join(RESULTS, fn)
            assert os.path.exists(path), "missing %s" % path
            vec, _ = per_seed_ft(fn)
            arms[name][K] = vec
    # LP-FT (ViT-L/14 laion2b frozen + linear probe)
    arms["ViT-L/14 LP-FT"] = {K: per_seed_lpft(K)[0] for K in (1, 2, 5, 10)}
    return arms


def paired_ci(a, b, n_boot=N_BOOT, seed=RNG_SEED):
    """Seed-level (cluster) bootstrap 95% CI of the mean paired difference a - b.

    a, b: 1-D arrays of length 15, aligned by seed (same support draw per index).
    Returns (mean_diff, lo, hi) as percentages.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape and a.shape[0] == 15
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot)
    idx = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        means[i] = diff[idx[i]].mean()
    lo = np.percentile(means, 2.5)
    hi = np.percentile(means, 97.5)
    return diff.mean() * 100, lo * 100, hi * 100


def verdict(ci_lo, ci_hi, borderline_pp=1.0):
    """Pre-committed rule (§6): CI spans 0 -> TIE / underpowered.
    Honesty flag (does NOT change the rule): a 'resolved' CI whose bound is within
    borderline_pp of 0 is barely distinguishable from a tie at this power -> flag it."""
    spans_zero = ci_lo <= 0 <= ci_hi
    if spans_zero:
        return "TIE / underpowered (CI spans 0)"
    direction = ">0" if ci_lo > 0 else "<0"
    closest = min(abs(ci_lo), abs(ci_hi))
    if closest < borderline_pp:
        return "resolved (%s) — BORDERLINE (CI bound %.2fpp, ~tie at this power)" % (direction, closest)
    return "resolved (%s)" % direction


def main():
    arms = load_all()
    axes = [
        # (axis label, first arm, second arm, caveat)
        ("SCALE (larger wins)", "ViT-L/14 CLIP FT", "ViT-B/32 CLIP FT",
         "clean: both contrastive CLIP laion2b, both full-FT"),
        ("PRETRAINING (contrastive wins)", "ViT-L/14 CLIP FT", "ViT-L/16 sup FT",
         "CAVEAT (D2): arch/patch/scale also differ (ViT-L/14 304M vs ViT-L/16 102M)"),
        ("PROTOCOL (full-FT wins)", "ViT-L/14 CLIP FT", "ViT-L/14 LP-FT",
         "clean: same CLIP ViT-L/14 laion2b backbone"),
    ]
    out = {}
    print("seed-paired 15-seed mean diff + bootstrap 95% CI (pp); + = first arm better\n")
    for K in (1, 2, 5, 10):
        print("K=%d" % K)
        out["K=%d" % K] = {}
        for label, a_name, b_name, caveat in axes:
            mean, lo, hi = paired_ci(arms[a_name][K], arms[b_name][K])
            v = verdict(lo, hi)
            spans_zero = lo <= 0 <= hi
            borderline = (not spans_zero) and min(abs(lo), abs(hi)) < 1.0
            out["K=%d" % K][label] = {
                "axis": label, "a": a_name, "b": b_name,
                # Full precision on purpose: the tex-vs-data gate formats
                # these with :.1f; rounding to 2 decimals first loses the
                # half-up boundary (e.g. 7.0527 -> 7.05 -> '7.0' instead of '7.1').
                "mean_diff_pp": float(mean), "ci95_lo_pp": float(lo),
                "ci95_hi_pp": float(hi), "spans_zero": bool(spans_zero),
                "borderline": bool(borderline), "verdict": v, "caveat": caveat,
                "a_mean_pp": float(arms[a_name][K].mean()) * 100,
                "b_mean_pp": float(arms[b_name][K].mean()) * 100,
            }
            print("  %-32s %+6.1f  [ %6.1f , %6.1f ]  %s" % (label, mean, lo, hi, v))
        print()
    outp = os.path.join(RESULTS, "m2m13_seedpaired_ci.json")
    json.dump({"rng_seed": RNG_SEED, "n_boot": N_BOOT,
               "method": "cluster (seed-level) bootstrap over 15 shared support draws",
               "result": out}, open(outp, "w"), indent=2)
    print("wrote", outp)


if __name__ == "__main__":
    main()
