"""Real-only vs full-pool fine-tuned ResNet-18: equivalence analysis.

The main text's "Robustness to synthetic training content" paragraph compares the
15-seed fine-tuned ResNet-18 on real-only training files (1,122) vs the full pool
(1,295) and currently says "equivalent at a +/-5 pp margin" backed only by a Welch
p=0.39. A non-significant difference test does not establish equivalence. This
script computes, from the two archived 15-seed lists:
  - Welch t-test (verify p ~= 0.39),
  - mean difference + 95% CI (Welch-Satterthwaite),
  - TOST equivalence at the +/-5 pp margin (two one-sided t-tests, alpha=0.05),
  - the 90% CI used by TOST,
with an explicit pairing rationale (unpaired: the arms differ in training pool, so
seed indices are not exchangeable across arms).

Inputs (archived):
  results/canonical_fig_artifacts.json  -> resnet/accs (15 seeds, full pool)
  results/synth_excluded_resnet.json    -> accs (15 seeds, real-only)
Output: results/real_only_resnet_equivalence_20261227.json
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'real_only_resnet_equivalence_20261227.json')

MARGIN_PP = 5.0


def t_sf(t, df):
    """Survival function P(T > t) of Student's t via the regularized incomplete beta.

    0.5 * I_x(df/2, 1/2) with x = df/(df+t^2) equals P(T > |t|); for t < 0 use
    symmetry P(T > t) = 1 - P(T > -t).
    """
    x = df / (df + t * t)
    upper = 0.5 * betainc(df / 2.0, 0.5, x)  # P(T > |t|)
    return upper if t >= 0 else 1.0 - upper


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a,b) via continued fraction (Lentz)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta)
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    else:
        return 1.0 - math.exp(math.log(1 - x) * b + math.log(x) * a - lbeta) * _betacf(b, a, 1 - x) / b


def _betacf(a, b, x):
    maxit, eps, fpmin = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def t_ppf(p, df):
    """Inverse t CDF by bisection (monotone)."""
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1.0 - t_sf(mid, df) < p:  # cdf(mid) < p
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def welch(a, b):
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se = math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t = (mb - ma) / se
    p_two = 2 * t_sf(abs(t), df)
    return ma, mb, mb - ma, se, df, t, p_two


def main():
    full = json.load(open(os.path.join(RESULTS, 'canonical_fig_artifacts.json')))['resnet']['accs']
    real = json.load(open(os.path.join(RESULTS, 'synth_excluded_resnet.json')))['accs']
    assert len(full) == 15 and len(real) == 15, "expected 15 seeds each"
    full = [x * 100 for x in full]   # to pp
    real = [x * 100 for x in real]

    ma, mb, diff, se, df, t, p_two = welch(full, real)  # diff = real - full
    tcrit = t_ppf(0.975, df)
    ci95 = (diff - tcrit * se, diff + tcrit * se)
    t90 = t_ppf(0.95, df)  # 90% CI -> two-sided 95th percentile (was 0.90 = 80% CI; fixed 2026-12-28)
    ci90 = (diff - t90 * se, diff + t90 * se)

    # TOST at +/- MARGIN_PP:
    #   H0-: mu <= -M  -> reject when T1 = (diff + M)/se is large, p1 = P(T >= T1)
    #   H0+: mu >= +M  -> reject when T2 = (diff - M)/se is small, p2 = P(T <= T2)
    T1 = (diff + MARGIN_PP) / se
    T2 = (diff - MARGIN_PP) / se
    p1 = t_sf(T1, df)    # P(T >= T1)
    p2 = t_sf(-T2, df)   # P(T <= T2) = P(T >= -T2) by symmetry
    tost_pass = (p1 < 0.05) and (p2 < 0.05)

    out = {
        'date': '2026-12-27',
        'purpose': 'Equivalence analysis for the real-only vs full-pool fine-tuned ResNet-18 '
                   'contrast: replaces the unsupported '
                   '"equivalent at a +/-5 pp margin" claim with CI + TOST evidence.',
        'script': 'scripts/analysis/real_only_resnet_equivalence_20261227.py',
        'inputs': {
            'full_pool': 'results/canonical_fig_artifacts.json resnet/accs (15 seeds, 1295 train)',
            'real_only': 'results/synth_excluded_resnet.json accs (15 seeds, 1122 train)',
        },
        'pairing_rationale': 'UNPAIRED: the arms differ in training pool (1295 vs 1122 images), '
                             'so batch composition differs and seed indices are not exchangeable '
                             'across arms; Welch/TOST treat them as independent samples.',
        'full_pool_mean_pp': round(ma, 3), 'full_pool_sd_pp': round(
            (sum((x - ma) ** 2 for x in full) / 14) ** 0.5, 3),
        'real_only_mean_pp': round(mb, 3), 'real_only_sd_pp': round(
            (sum((x - mb) ** 2 for x in real) / 14) ** 0.5, 3),
        'diff_real_minus_full_pp': round(diff, 3),
        'welch_t': round(t, 4), 'welch_df': round(df, 2), 'welch_p_two_sided': round(p_two, 4),
        'ci95_pp': [round(ci95[0], 3), round(ci95[1], 3)],
        'ci90_pp': [round(ci90[0], 3), round(ci90[1], 3)],
        'tost_margin_pp': MARGIN_PP,
        'tost_p1': round(p1, 6), 'tost_p2': round(p2, 6),
        'tost_equivalence_accepted_alpha_0.05': tost_pass,
        'conclusion': ('the real-only mean is within the +/-5 pp equivalence margin '
                       '(90% CI fully inside; TOST accepted at alpha=0.05)'
                       if tost_pass else 'equivalence NOT established at +/-5 pp'),
    }
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print(f"Wrote {OUT}")


if __name__ == '__main__':
    main()
