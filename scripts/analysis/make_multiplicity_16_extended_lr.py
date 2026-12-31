"""Generator for results/multiplicity_16_matched_extended_lr.json.

Extended-LR *sensitivity* recomputation of the 16-contrast matched-budget
multiplicity family.  The canonical family stays in
results/multiplicity_16_matched_corrected.json; this script first reproduces that
file byte-for-value as a hard precondition, then substitutes the extended-LR
ResNet stage-2 winner for K=5 and K=10 (K=1/2 are unchanged) and recomputes:

  - delta_pp      : mean of the 15 per-seed (CLIP - ResNet) differences, in pp
  - p_two         : two-sided paired t-test p-value (n=15 seeds)
  - p_holm        : Holm-Bonferroni over the full family of 16, alpha = 0.05
  - wilcoxon_p    : Wilcoxon signed-rank p-value (default Pratt-free zero handling)
  - bootstrap_ci  : BCa 95% CI for the mean paired difference (B=20000, seed 0)
  - wtl           : [wins, ties, losses] for CLIP across the 15 seeds

Sign convention: delta_pp > 0 means CLIP leads; < 0 means ResNet leads.

Pairing precondition: every source store uses the identical per-seed support
sets (kshot_subset_idx(y, K, seed+500), offset 500), so the per-seed differences
are within-subject.  The extended-LR store is asserted to carry the same 15
seeds and the same support size as the published matched store.

Default mode verifies the on-disk file against a fresh recomputation (fails
loudly on drift); --write regenerates it.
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
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

K_SHOTS = [1, 2, 5, 10]
ALPHA = 0.05
N_BOOT = 20000
BOOT_SEED = 0
BOOT_METHOD = "BCa"
BOOT_CONFIDENCE = 0.95

OUTFILE = RESULTS / "multiplicity_16_matched_extended_lr.json"
OLD_OUTFILE = RESULTS / "multiplicity_16_matched_corrected.json"
SCRIPT_PATH = Path(__file__).resolve().relative_to(ROOT).as_posix()
DESCRIPTION = (
    "Extended-LR sensitivity of the 16-contrast matched-budget multiplicity "
    "family: paired t, Wilcoxon and BCa bootstrap recomputed with the "
    "extended-LR ResNet stage-2 winner at K=5 and K=10"
)

DFN_FROZEN_STORE = "clip_fewshot.json"
LAION_FROZEN_STORE = "laion_fewshot_canonical.json"
CLIP_FT_STORES = {
    (1, "dfn"): "p3b_clip_finetune_kshot_k1_dfn.json",
    (1, "laion"): "p3b_clip_finetune_kshot_k1_laion.json",
    (2, "dfn"): "p3b_clip_finetune_kshot_k2_dfn.json",
    (2, "laion"): "p3b_clip_finetune_kshot_k2_laion.json",
    (5, "dfn"): "p3c_clip_finetune_kshot_dfn.json",
    (5, "laion"): "p3b_clip_finetune_kshot.json",
    (10, "dfn"): "p3c_clip_finetune_kshot_dfn_k10.json",
    (10, "laion"): "p3b_clip_finetune_kshot_k10.json",
}
RESNET_STORES = {
    1: "p3b_resnet_kshot_matched_k1.json",
    2: "p3b_resnet_kshot_matched_k2.json",
    5: "p3b_resnet_kshot_matched.json",
    10: "p3b_resnet_kshot_matched_k10.json",
}
NEW_RESNET_STORES = {
    5: "resnet_kshot_lr_extend_5_20261104.json",
    10: "resnet_kshot_lr_extend_10_20261104.json",
}

EXPECTED = {
    "K=5 LAION FT": {
        "delta_pp_new": 7.777, "p_two_new": 1.84e-5, "p_holm_new": 1.47e-4,
    },
    "K=5 DFN FT": {
        "delta_pp_new": 9.034, "p_two_new": 1.34e-6, "p_holm_new": 1.47e-5,
    },
    "K=10 LAION FT": {
        "delta_pp_new": 2.609, "p_two_new": 0.1253, "p_holm_new": 0.2507,
        "wilcoxon_p_new": 0.0934, "bootstrap_ci95_pp_new": [-0.48, 5.56],
        "wtl_new": [10, 2, 3], "survive_new": False,
    },
    "K=10 DFN FT": {
        "delta_pp_new": 8.453, "p_two_new": 1.79e-6, "p_holm_new": 1.79e-5,
    },
}
EXPECTED_NEW_MEANS = {5: 68.068, 10: 76.667}
EXPECTED_SURVIVORS = {"holm_old": 15, "holm_new": 14, "bootstrap_new": 14, "wilcoxon_new": 13}


def load(name):
    return json.loads((DATA / name).read_text())


def check_paired_precondition(store_a, store_b, label):
    assert len(store_a["stage2_final"]["accs"]) == len(store_b["stage2_final"]["accs"]) == 15, label
    assert store_a["seed_offset"] == store_b["seed_offset"] == 500, label
    assert store_a["support_draw"] == store_b["support_draw"], label


def check_extended_precondition(old_store, new_store, label):
    stage = new_store["stage2_new_winner"]
    per_seed = stage["per_seed"]
    assert new_store["K"] == old_store["K"], label
    assert stage["n_seeds"] == old_store["stage2_final"]["n_seeds"] == 15, label
    assert [p["seed"] for p in per_seed] == list(range(15)), label
    assert len(stage["accs"]) == 15, label
    assert np.allclose([p["test"] for p in per_seed], stage["accs"]), label
    assert all(p["n_support"] == old_store["K"] * 16 for p in per_seed), label
    assert new_store["union_winner"]["lr"] == per_seed[0]["lr"], label
    assert new_store["union_winner"]["epochs"] == per_seed[0]["epochs"], label


def resnet_accs(k, extended, stores, new_stores):
    if extended and k in new_stores:
        return np.asarray([p["test"] for p in new_stores[k]["stage2_new_winner"]["per_seed"]], dtype=float)
    return np.asarray(stores[k]["stage2_final"]["accs"], dtype=float)


def build_pairs(extended, stores, new_stores, frozen, clip_ft):
    """Return 16 (label, CLIP accs, ResNet accs) tuples in canonical order."""
    pairs = []
    for k in K_SHOTS:
        rn = resnet_accs(k, extended, stores, new_stores)
        for ckpt, frozen_j in (("DFN", frozen["DFN"]), ("LAION", frozen["LAION"])):
            c = np.asarray(frozen_j[f"K={k}"]["accs"], dtype=float)
            label = f"K={k} {ckpt} frozen"
            assert len(c) == len(rn) == 15, label
            pairs.append((label, c, rn, None))
        for ckpt in ("DFN", "LAION"):
            ft_store = clip_ft[(k, ckpt.lower())]
            c = np.asarray(ft_store["stage2_final"]["accs"], dtype=float)
            label = f"K={k} {ckpt} FT"
            check_paired_precondition(ft_store, stores[k], label)
            if k in new_stores:
                check_extended_precondition(stores[k], new_stores[k], label)
            pairs.append((label, c, rn, ft_store))
    assert len(pairs) == 16
    return pairs


def wtl(diffs):
    return [int(np.sum(diffs > 0)), int(np.sum(diffs == 0)), int(np.sum(diffs < 0))]


def paired_t(diffs):
    t, p = stats.ttest_rel(diffs, np.zeros(len(diffs)))
    return float(t), float(p)


def holm(pvals):
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    running = 0.0
    adj = [0.0] * n
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * pvals[idx])
        adj[idx] = running
    return adj


def old_family(stores, frozen, clip_ft):
    """Bit-for-bit the computation in scripts/make_multiplicity_16_corrected.py."""
    systematics = []
    for label, c, rn, _ in build_pairs(False, stores, {}, frozen, clip_ft):
        diffs = c - rn
        _, p_two = paired_t(diffs)
        systematics.append({
            "name": label,
            "p_two": p_two,
            "delta_pp": 100.0 * float(np.mean(diffs)),
            "wtl": wtl(diffs),
        })
    ph = holm([s["p_two"] for s in systematics])
    for i, s in enumerate(systematics):
        s["p_holm"] = ph[i]
        s["survive"] = bool(s["p_holm"] <= ALPHA)
    systematics.sort(key=lambda s: s["p_two"])
    return systematics


def assert_old_family_reproduced(systematics):
    """Hard precondition: the read-only base family must match the stored file."""
    old_disk = json.loads(OLD_OUTFILE.read_text())
    regen = {
        "description": "Corrected 16-contrast multiplicity family with two-sided paired t-test p-values",
        "n_contrasts": len(systematics),
        "n_survive_holm": sum(s["survive"] for s in systematics),
        "contrasts": systematics,
    }
    assert old_disk["description"] == regen["description"], "old family description drift"
    assert old_disk["n_contrasts"] == regen["n_contrasts"] == 16, "old family size drift"
    assert old_disk["n_survive_holm"] == regen["n_survive_holm"] == 15, "old family survivor drift"
    assert [s["name"] for s in old_disk["contrasts"]] == [s["name"] for s in systematics], "old family order drift"
    for disk, fresh in zip(old_disk["contrasts"], systematics):
        for key in ("delta_pp", "p_two", "p_holm"):
            tol = 1e-9 * max(1.0, abs(fresh[key]))
            assert abs(disk[key] - fresh[key]) <= tol, (disk["name"], key, disk[key], fresh[key])
        assert disk["wtl"] == fresh["wtl"], (disk["name"], "wtl")
        assert disk["survive"] == fresh["survive"], (disk["name"], "survive")


def bootstrap_ci(diffs):
    res = stats.bootstrap(
        (diffs,), np.mean,
        confidence_level=BOOT_CONFIDENCE,
        n_resamples=N_BOOT,
        random_state=BOOT_SEED,
        method=BOOT_METHOD,
    )
    lo, hi = res.confidence_interval
    return [100.0 * float(lo), 100.0 * float(hi)]


def new_family(stores, new_stores, frozen, clip_ft):
    old_by_name = {s["name"]: s for s in old_family(stores, frozen, clip_ft)}
    rows = []
    for label, c, rn, _ in build_pairs(True, stores, new_stores, frozen, clip_ft):
        diffs = c - rn
        _, p_new = paired_t(diffs)
        try:
            w_p = float(stats.wilcoxon(c, rn).pvalue)
        except ValueError:
            w_p = float("nan")
        ci = bootstrap_ci(diffs)
        old = old_by_name[label]
        rows.append({
            "name": label,
            "delta_pp_old": old["delta_pp"],
            "delta_pp_new": 100.0 * float(np.mean(diffs)),
            "p_two_old": old["p_two"],
            "p_two_new": p_new,
            "p_holm_old": old["p_holm"],
            "wtl_old": old["wtl"],
            "wtl_new": wtl(diffs),
            "wilcoxon_p_new": w_p,
            "bootstrap_ci95_pp_new": ci,
        })

    for key, col in (("p_holm_new", "p_two_new"), ("wilcoxon_p_holm_new", "wilcoxon_p_new")):
        adj = holm([r[col] for r in rows])
        for r, ph in zip(rows, adj):
            r[key] = ph
    for r in rows:
        r["survive_old"] = bool(r["p_holm_old"] <= ALPHA)
        r["survive_new"] = bool(r["p_holm_new"] <= ALPHA)
        r["wilcoxon_survive_new"] = bool(r["wilcoxon_p_holm_new"] <= ALPHA)
        lo, hi = r["bootstrap_ci95_pp_new"]
        r["bootstrap_survive_new"] = bool(lo > 0.0 or hi < 0.0)
    rows.sort(key=lambda r: r["p_two_new"])
    return rows


def build_output(stores, new_stores, frozen, clip_ft):
    rows = new_family(stores, new_stores, frozen, clip_ft)
    by_name = {r["name"]: r for r in rows}
    for name, exp in EXPECTED.items():
        r = by_name[name]
        for key, val in exp.items():
            got = r[key]
            if isinstance(val, list):
                assert np.allclose(got, val, atol=0.01), (name, key, got, val)
            elif key in ("delta_pp_new",):
                assert abs(got - val) <= 0.01, (name, key, got, val)
            else:
                tol = max(0.005, 0.02 * abs(val))
                assert abs(got - val) <= tol, (name, key, got, val)
    for k, mean_pct in EXPECTED_NEW_MEANS.items():
        got = 100.0 * float(np.mean(resnet_accs(k, True, stores, new_stores)))
        assert abs(got - mean_pct) <= 0.01, (k, got, mean_pct)
    counts = {
        "holm_old": sum(r["survive_old"] for r in rows),
        "holm_new": sum(r["survive_new"] for r in rows),
        "bootstrap_new": sum(r["bootstrap_survive_new"] for r in rows),
        "wilcoxon_new": sum(r["wilcoxon_survive_new"] for r in rows),
    }
    assert counts == EXPECTED_SURVIVORS, (counts, EXPECTED_SURVIVORS)
    return {
        "description": DESCRIPTION,
        "script": SCRIPT_PATH,
        "analysis": (
            "Sensitivity analysis only. The canonical matched-budget family is "
            "results/multiplicity_16_matched_corrected.json and is left unchanged; "
            "K=1/2 contrasts are identical here, K=5/10 substitute the "
            "extended-LR ResNet stage-2 winner outside the matched 9-config budget."
        ),
        "alpha": ALPHA,
        "n_contrasts": len(rows),
        "n_survive_holm_old": counts["holm_old"],
        "n_survive_holm_new": counts["holm_new"],
        "n_survive_bootstrap_new": counts["bootstrap_new"],
        "n_survive_wilcoxon_holm_new": counts["wilcoxon_new"],
        "pairing": {
            "n_seeds": 15,
            "seed_offset": 500,
            "sign": "CLIP - ResNet",
            "support_draw": "coop_experiment.kshot_subset_idx(y, K, seed+500)",
        },
        "bootstrap": {
            "n_resamples": N_BOOT,
            "random_state": BOOT_SEED,
            "method": BOOT_METHOD,
            "confidence_level": BOOT_CONFIDENCE,
            "statistic": "mean of the 15 seed-paired differences",
        },
        "resnet_stage2_mean_pct": {
            "matched": {str(k): round(100.0 * float(np.mean(stores[k]["stage2_final"]["accs"])), 3)
                        for k in K_SHOTS},
            "extended_lr": {str(k): round(100.0 * float(np.mean(resnet_accs(k, True, stores, new_stores))), 3)
                            for k in (5, 10)},
        },
        "data_sources": {
            "old_family": OLD_OUTFILE.relative_to(DATA).as_posix(),
            "dfn_frozen": DFN_FROZEN_STORE,
            "laion_frozen": LAION_FROZEN_STORE,
            "clip_ft": {f"K={k} {ck}": f for (k, ck), f in CLIP_FT_STORES.items()},
            "resnet_matched": {f"K={k}": f for k, f in RESNET_STORES.items()},
            "resnet_extended_lr": {f"K={k}": f for k, f in NEW_RESNET_STORES.items()},
        },
        "validation": {
            "old_family_reproduced_exactly": True,
            "critical_numbers_asserted": True,
        },
        "contrasts": rows,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true",
                    help="regenerate multiplicity_16_matched_extended_lr.json (default: verify only)")
    args = ap.parse_args()

    stores = {k: load(f) for k, f in RESNET_STORES.items()}
    new_stores = {k: load(f) for k, f in NEW_RESNET_STORES.items()}
    frozen = {"DFN": load(DFN_FROZEN_STORE), "LAION": load(LAION_FROZEN_STORE)}
    clip_ft = {kk: load(f) for kk, f in CLIP_FT_STORES.items()}

    assert_old_family_reproduced(old_family(stores, frozen, clip_ft))
    print("VERIFIED: old family reproduction matches results/multiplicity_16_matched_corrected.json")
    regen = build_output(stores, new_stores, frozen, clip_ft)

    print(f"\n{'contrast':<20} {'old pp':>9} {'new pp':>9} {'p_new':>11} {'holm_new':>11} "
          f"{'boot CI (pp)':>18} survive")
    for r in regen["contrasts"]:
        lo, hi = r["bootstrap_ci95_pp_new"]
        print(f"{r['name']:<20} {r['delta_pp_old']:+9.3f} {r['delta_pp_new']:+9.3f} "
              f"{r['p_two_new']:11.3e} {r['p_holm_new']:11.3e} "
              f"[{lo:+6.2f},{hi:+6.2f}] {'yes' if r['survive_new'] else 'NO'}")
    print(f"\nsurvivors: Holm old {regen['n_survive_holm_old']}/16 -> new "
          f"{regen['n_survive_holm_new']}/16 (paired t and bootstrap "
          f"{regen['n_survive_bootstrap_new']}/16, Wilcoxon "
          f"{regen['n_survive_wilcoxon_holm_new']}/16)")

    if not OUTFILE.exists():
        if not args.write:
            print(f"\n{OUTFILE.relative_to(ROOT)} does not exist; rerun with --write to create it.",
                  file=sys.stderr)
            return 1
        OUTFILE.write_text(json.dumps(regen, indent=2) + "\n")
        print(f"\nWrote {OUTFILE.relative_to(ROOT)}.")
        return 0

    existing = json.loads(OUTFILE.read_text())
    if existing != regen:
        if not args.write:
            print(f"\nFAILED verification: fresh recomputation differs from {OUTFILE.relative_to(ROOT)}.",
                  file=sys.stderr)
            return 1
        OUTFILE.write_text(json.dumps(regen, indent=2) + "\n")
        print(f"\nMismatch detected; {OUTFILE.relative_to(ROOT)} overwritten.", file=sys.stderr)
        return 2
    print(f"\nVERIFIED: fresh recomputation matches {OUTFILE.relative_to(ROOT)}.")
    if args.write:
        text = json.dumps(regen, indent=2) + "\n"
        if text != OUTFILE.read_text():
            OUTFILE.write_text(text)
            print("Rewrote file (values matched, formatting refreshed).")
        else:
            print("Byte-identical; file left untouched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
