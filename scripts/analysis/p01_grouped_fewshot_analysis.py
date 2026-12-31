#!/usr/bin/env python3
"""P0.1 grouped few-shot (Wave 2) — rigorous paired analysis.

Applies the pre-registered P0.1 decision rule (REVIVAL_PLAN §P0.1):
  "if fine-tuned CLIP still leads ResNet in the grouped design, the headline is
   leakage-robust; if it does not, the few-shot/full-data lead must be demoted to
   'image-level split only, pending grouped replication'."

Data: raw (arm, K, fold, seed) cells from the two Wave-2 checkpoints
  data/.ckpt_gfs_20261213_gpu0.json  (K=1,2,5)
  data/.ckpt_gfs_20261213_gpu1.json  (K=10)
Each arm/K = 5 folds x 3 seeds = 15 runs.  Independent unit = FOLD (5); seeds are
replicates within fold.  We report BOTH the (fold,seed)-level (n=15, matches the
paper's existing grouped convention) and the conservative fold-level (n=5).

Contrasts (Finding-1 replication): {laion2b, dfn_clip} minus resnet18, per K.
Family for multiplicity: 2 arms x 4 K = 8 (fold,seed)-level contrasts.

Reproducible:  python3 scripts/p01_grouped_fewshot_analysis.py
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
import math
import os
import random
from statistics import mean, stdev

from scipy import stats as _st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N_BOOT = 20000
BOOT_SEED = 20261214
ALPHA = 0.05
K_VALUES = (1, 2, 5, 10)
CLIP_ARMS = ("laion2b", "dfn_clip")
BASE = "resnet18"

CKPTS = [
    os.path.join(ROOT, "data", ".ckpt_gfs_20261213_gpu0.json"),
    os.path.join(ROOT, "data", ".ckpt_gfs_20261213_gpu1.json"),
]


def load_cells():
    """Return {arm: {K: {(fold,seed): test}}}."""
    cells = {}
    for path in CKPTS:
        d = json.load(open(path))
        for key, v in d["completed"].items():
            arm = v["arm"]; K = v["K"]; fold = v["fold"]; seed = v["seed"]
            cells.setdefault(arm, {}).setdefault(K, {})[(fold, seed)] = v["test"]
    return cells


def paired_diffs(a, b):
    """a,b: {(fold,seed): val} -> list of a-b over the shared (fold,seed) keys, sorted."""
    keys = sorted(set(a) & set(b))
    assert len(keys) == 15, f"expected 15 (fold,seed) pairs, got {len(keys)}"
    return [a[k] - b[k] for k in keys]


def t_test_p(diffs):
    n = len(diffs)
    md = mean(diffs)
    sd = stdev(diffs)
    if sd == 0:
        return 0.0 if md != 0 else 1.0
    t = md / (sd / math.sqrt(n))
    return float(2 * _st.t.sf(abs(t), df=n - 1))


def bootstrap_ci(diffs, seed=BOOT_SEED, n_boot=N_BOOT, alpha=ALPHA):
    rng = random.Random(seed)
    n = len(diffs)
    md = mean(diffs)
    boot = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boot.append(sum(diffs[i] for i in idx) / n)
    boot.sort()
    lo = boot[int(alpha / 2 * n_boot)]
    hi = boot[int((1 - alpha / 2) * n_boot)]
    return md, lo, hi


def detection_limit(diffs, power=0.80, alpha=ALPHA):
    """MDE (pp) at given power for n paired obs. t-approx (df large enough here)."""
    n = len(diffs)
    sd = stdev(diffs)
    # t critical values (approx; n>=5 fine)
    tcrit_a = 2.306 if n == 5 else 2.145   # two-sided alpha/2
    tcrit_p = 0.896 if n == 5 else 0.844   # power
    mde = (tcrit_a + tcrit_p) * sd / math.sqrt(n)
    return mde * 100


def fold_level(cells_arm, K):
    """mean per fold -> 5 fold-level values."""
    per = cells_arm[K]
    folds = {}
    for (f, s), v in per.items():
        folds.setdefault(f, []).append(v)
    return [mean(v) for f, v in sorted(folds.items())]


def main():
    cells = load_cells()
    for arm in (CLIP_ARMS + (BASE,)):
        for K in K_VALUES:
            assert K in cells.get(arm, {}), f"missing {arm} K={K}"
            assert len(cells[arm][K]) == 15, f"{arm} K={K} != 15 runs"

    rows = []
    for arm in CLIP_ARMS:
        for K in K_VALUES:
            diffs = paired_diffs(cells[arm][K], cells[BASE][K])
            md, lo, hi = bootstrap_ci(diffs)
            p = t_test_p(diffs)
            # fold-level conservative
            fa = fold_level(cells[arm], K); fb = fold_level(cells[BASE], K)
            fdiffs = [x - y for x, y in zip(fa, fb)]
            fmd, flo, fhi = bootstrap_ci(fdiffs)
            fp = t_test_p(fdiffs)
            rows.append(dict(arm=arm, K=K, md=md, lo=lo, hi=hi, p=p,
                             fmd=fmd, flo=flo, fhi=fhi, fp=fp,
                             mde15=detection_limit(diffs), mde5=detection_limit(fdiffs)))

    # Holm-Bonferroni over the 8 (fold,seed)-level contrasts
    fam = sorted(rows, key=lambda r: r["p"])
    m = len(fam)
    holm = {}
    for rank, r in enumerate(fam, start=1):
        adj = min(1.0, r["p"] * (m - rank + 1))
        holm[(r["arm"], r["K"])] = adj
    # enforce monotonicity (Holm step-up)
    running = 0.0
    for rank, r in enumerate(fam, start=1):
        running = max(running, min(1.0, r["p"] * (m - rank + 1)))
        holm[(r["arm"], r["K"])] = running

    print("=== P0.1 grouped few-shot: CLIP − ResNet-18 (paired) ===")
    print(f"{'arm':<9}{'K':<4}{'Δ(pp)':>7}  {'(fold,seed)95CI(pp)':>20}  {'t-p':>8} "
          f"{'Holm':>8}  {'fold(5)95CI(pp)':>17}  {'f-p':>7}")
    for arm in CLIP_ARMS:
        for K in K_VALUES:
            r = next(x for x in rows if x["arm"] == arm and x["K"] == K)
            hp = holm[(arm, K)]
            sig = "sig" if hp < ALPHA else "ns"
            fsig = "sig" if r["fp"] < ALPHA else "ns"
            print(f"{arm:<9}{K:<4}{r['md']*100:>+7.1f}  "
                  f"[{r['lo']*100:>+5.1f},{r['hi']*100:>+5.1f}]  {r['p']:>8.4f} "
                  f"{hp:>8.4f}  [{r['flo']*100:>+5.1f},{r['fhi']*100:>+5.1f}]  {r['fp']:>7.4f}  "
                  f"({sig}/{fsig})")
        print()

    print(f"Detection limits: n=15 (fold,seed): ~{rows[0]['mde15']:.1f} pp "
          f"(varies by contrast); n=5 (fold): ~{rows[0]['mde5']:.1f} pp")

    # Decision rule (P0.1): does fine-tuned CLIP (both checkpoints) still lead ResNet in grouped?
    print("\n=== P0.1 decision rule (pre-registered) ===")
    laion_leads = all(holm[("laion2b", K)] < ALPHA for K in K_VALUES)
    laion_any = any(holm[("laion2b", K)] < ALPHA for K in K_VALUES)
    dfn_leads = all(holm[("dfn_clip", K)] < ALPHA for K in K_VALUES)
    dfn_trails = sum(1 for K in K_VALUES if next(x for x in rows if x["arm"] == "dfn_clip" and x["K"] == K)["md"] < 0)
    print(f"  LAION-2B leads ResNet at all K (Holm<0.05): {laion_leads}  (any K: {laion_any})")
    print(f"  DFN-CLIP leads ResNet at all K (Holm<0.05): {dfn_leads}  (trails at {dfn_trails}/4 K by point est.)")
    if laion_leads and dfn_leads:
        print("  => BOTH checkpoints lead: headline leakage-ROBUST.")
    elif laion_any or (next(x for x in rows if x['arm']=='dfn_clip' and x['K']==1)['md'] >= 0):
        print("  => CHECKPOINT-DEPENDENT: LAION-2B leads, DFN-CLIP does not.")
        print("     Per rule, the headline 'fine-tuned CLIP leads' is NOT fully leakage-robust.")
        print("     Demote to 'holds for LAION-2B; DFN-CLIP checkpoint-dependent' (image-level lead).")
    else:
        print("  => NEITHER robustly leads: demote headline to 'image-level split only'.")


if __name__ == "__main__":
    main()
