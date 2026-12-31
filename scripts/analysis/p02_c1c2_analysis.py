#!/usr/bin/env python3
"""P0.2 same-architecture (C1/C2) paired-analysis.

Computes the seed-paired 95% CIs for the two pretraining contrasts, per K,
using BOTH the pre-registered bootstrap (n_boot=20000, seed=20261214) and a
t-approximation for cross-check. Applies the pre-registered decision rules
R1-R5 (plans/protocols/P02_SAMEARCH_PREREGISTRATION.md).

SINGLE SOURCE OF TRUTH: data/{arm}_kshot_k{K}.json  (stage2_final.accs).
No test-set value is used in selection; stage-2 seeds are the 15 shared
support draws (seed+500), index-identical across paired arms (asserted at
run time in scripts/ft_common.py:88-90).

Reproducible:  python3 scripts/p02_c1c2_analysis.py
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
N_BOOT = 20000
BOOT_SEED = 20261214
ALPHA = 0.05

C1 = ("clip_rn50_openai", "in_rn50")          # CLIP vs IN-1k, same CNN (RN50)
C2 = ("clip_vitb16_laion", "in_vitb16")        # CLIP vs IN-1k, same ViT (B/16)
K_VALUES = (1, 2, 5, 10)


def load_accs(arm, k):
    p = os.path.join(DATA, f"{arm}_kshot_k{k}.json")
    with open(p) as fh:
        d = json.load(fh)
    s2 = d["stage2_final"]
    if s2.get("n_seeds", 0) < 15:
        raise RuntimeError(f"{p}: stage2 n_seeds < 15")
    return s2["accs"]


def t_ci(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    md = sum(d) / n
    sd = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1))
    sem = sd / math.sqrt(n)
    return md, md - 1.96 * sem, md + 1.96 * sem


def bootstrap_ci(a, b):
    rng = random.Random(BOOT_SEED)
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    boot = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        boot.append(sum(d[i] for i in idx) / n)
    boot.sort()
    lo = boot[int(ALPHA / 2 * N_BOOT)]
    hi = boot[int((1 - ALPHA / 2) * N_BOOT)]
    return sum(d) / n, lo, hi


def verdict(lo, hi):
    if lo > 0:
        return "CLIP+"
    if hi < 0:
        return "IN+"
    return "TIE"


def main():
    rows = []
    for k in K_VALUES:
        for pair, label in ((C1, "C1"), (C2, "C2")):
            a = load_accs(pair[0], k)
            b = load_accs(pair[1], k)
            md_b, lo_b, hi_b = bootstrap_ci(a, b)
            md_t, lo_t, hi_t = t_ci(a, b)
            vb, vt = verdict(lo_b, hi_b), verdict(lo_t, hi_t)
            assert vb == vt, f"method disagreement at {label} K={k}: {vb} vs {vt}"
            rows.append(dict(label=label, k=k, d=md_b, lo=lo_b, hi=hi_b, v=vb))

    print(f"{'pair':<5}{'K':<4}{'Δ(pp)':>8}  {'bootstrap 95%CI(pp)':>22}  verdict")
    for r in rows:
        print(f"{r['label']:<5}{r['k']:<4}{r['d']*100:>+8.1f}  "
              f"[{r['lo']*100:>+5.1f}, {r['hi']*100:>+5.1f}]  {r['v']}")

    # Decision-rule mapping (pre-registered R1-R5)
    print("\n--- Decision-rule mapping (R1-R5) ---")
    def find(label, k):
        return next(r for r in rows if r["label"] == label and r["k"] == k)
    for k in K_VALUES:
        r = find("C1", k)
        tag = "R1(separator)" if r["v"] != "TIE" else "R3(tie)"
        if r["v"] == "IN+":
            tag += "+R4(reversal)"
        print(f"C1 K={k:<3} {r['v']:<6} -> {tag}")
        r = find("C2", k)
        tag = "R2(separator)" if r["v"] != "TIE" else "R3(tie)"
        if r["v"] == "IN+":
            tag += "+R4(reversal)"
        print(f"C2 K={k:<3} {r['v']:<6} -> {tag}")

    # R5: all 16 cells present
    n_cells = sum(1 for k in K_VALUES for pair in (C1, C2)
                  for a in pair if os.path.exists(os.path.join(DATA, f"{a}_kshot_k{k}.json")))
    print(f"\nR5 grid completeness: {n_cells}/16 arm-K cells present")
    assert n_cells == 16, "P0.2 grid incomplete — do not add manuscript claims"


if __name__ == "__main__":
    main()
