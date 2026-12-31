"""R-09 recompute (2026-12-26, CPU only — no GPU, no model training).

The 2026-12-06 file results/r9_probe_vs_resnet_mcnemar_20261206.json paired
the CLIP probes against the LEGACY p2 ResNet prediction set
(data/p2_resnet_full_preds.npy, 122/138 = 88.41%; results/p2_results.json
"resnet_full"), not against the canonical representative ResNet seed-0
(results/canonical_fig_artifacts.json, resnet/seed0/preds, 120/138 = 87.0%).
Hence its b/c broke the identity b-c = probe_correct - 120 (e.g. DFN C=100:
8/10, b-c=-2, against the manuscript's 119/138 probe), and parts of the manuscript inherited those legacy numbers while other parts correctly used the canonical seed-0 set (11/12).

This script restores the canonical pairing from archived artifacts only:
  * CLIP side: refit LogisticRegression(C, max_iter=5000, random_state=42)
    on 100% of the cached canonical features
    (data/canonical_clip_features_dfn.npz, data/clip_features_laion_clean.npz)
    — the same fit whose DFN C=1 / C=100 predictions reproduce
    results/canonical_fig_artifacts.json clip/linear_C1 and linear_bestC
    exactly (asserted below).
  * ResNet side: archived resnet/seed0/preds (120/138; asserted).
  * McNemar: exact two-sided, computed two independent ways
    (math.comb binomial sum and scipy.stats.binomtest); asserted equal.
    Identity b-c == probe_correct - 120 asserted for every cell.

Precondition: the pre-existing results/r9_probe_vs_resnet_mcnemar_20261206.json
must still carry its frozen MD5 9095113a79675ad43a2a7a6c6860a0ac
(verified before the swap; a /tmp backup is kept by the caller).
Writes the corrected file to the same path. Update MD5SUMS afterwards.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import sklearn
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "r9_probe_vs_resnet_mcnemar_20261206.json")
PRE_SWAP_MD5 = "9095113a79675ad43a2a7a6c6860a0ac"

CLIP_SOURCES = {
    "dfn_clip": ("data/canonical_clip_features_dfn.npz", "train", "train_y",
                 "test", "test_y"),
    "laion2b": ("data/clip_features_laion_clean.npz", "train_feats",
                "train_labels", "test_feats", "test_labels"),
}
CLASS_NAMES = ["anthracnose", "black_shank", "brown_spot", "cmv", "frog_eye",
               "genetic_abnormality", "healthy", "nematodes",
               "potato_tuber_moth", "pvy", "sunscald", "target_spot", "tmv",
               "tswv", "weather_fleck", "wildfire"]


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def mcnemar_comb(p1, p2, y):
    b = int(((p1 == y) & (p2 != y)).sum())
    c = int(((p1 != y) & (p2 == y)).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(p, 1.0)


def main():
    assert md5(OUT) == PRE_SWAP_MD5, (
        f"pre-swap MD5 mismatch: {md5(OUT)} != {PRE_SWAP_MD5}; "
        "refusing to overwrite an unexpected file")

    art = json.load(open(os.path.join(ROOT, "results",
                                      "canonical_fig_artifacts.json")))
    y = np.load(os.path.join(ROOT, "data", "p2_test_labels.npy")).astype(int)
    assert np.array_equal(np.array(art["clip"]["test_labels"]), y), \
        "artifact test-label order differs from p2_test_labels"
    resnet_seed0 = np.array(art["resnet"]["seed0"]["preds"])
    assert int((resnet_seed0 == y).sum()) == 120, "resnet seed0 != 120/138"

    out = {
        "recomputed": "2026-12-26",
        "device": "cpu",
        "sklearn_version": sklearn.__version__,
        "provenance": {
            "clip_features": {k: v[0] for k, v in CLIP_SOURCES.items()},
            "clip_fit": "LogisticRegression(C, max_iter=5000, "
                        "random_state=42) refit on 100% train; "
                        "DFN C=1/C=100 predictions reproduce "
                        "results/canonical_fig_artifacts.json "
                        "clip/linear_C1 and clip/linear_bestC exactly",
            "resnet_seed0": "results/canonical_fig_artifacts.json "
                            "resnet/seed0/preds (120/138 = 87.0%)",
            "supersedes": "2026-12-06 pairing against legacy "
                          "data/p2_resnet_full_preds.npy (122/138); "
                          "pre-swap MD5 " + PRE_SWAP_MD5,
            "mcnemar": "exact two-sided, per-image correctness; "
                       "math.comb sum cross-checked against "
                       "scipy.stats.binomtest; identity "
                       "b-c == probe_correct - 120 asserted",
        },
    }

    for tag, (fname, tk, yk, xk, yx) in CLIP_SOURCES.items():
        z = np.load(os.path.join(ROOT, fname))
        Xtr, ytr = z[tk], z[yk].astype(int)
        Xte, yte = z[xk], z[yx].astype(int)
        assert np.array_equal(yte, y), f"{tag}: test label order mismatch"
        out[tag] = {}
        for C in (1.0, 100.0):
            probe = LogisticRegression(C=C, max_iter=5000,
                                       random_state=42).fit(Xtr, ytr)
            p = probe.predict(Xte)
            if tag == "dfn_clip":
                art_key = "linear_C1" if C == 1.0 else "linear_bestC"
                assert np.array_equal(
                    np.array(art["clip"][art_key]["preds"]), p), \
                    f"DFN C={C} predictions do not reproduce {art_key}"
            b, c, p_comb = mcnemar_comb(p, resnet_seed0, y)
            p_scipy = float(binomtest(min(b, c), b + c, 0.5,
                                      alternative="two-sided").pvalue)
            assert abs(p_comb - p_scipy) < 1e-12, (tag, C, p_comb, p_scipy)
            assert b - c == int((p == y).sum()) - 120, (tag, C, b, c)
            flips = {}
            for ci, name in enumerate(CLASS_NAMES):
                f = int(((p != resnet_seed0) & (y == ci)).sum())
                if f:
                    flips[name] = f
            out[tag][f"C{int(C)}"] = {
                "probe_acc": round(float((p == y).mean()), 4),
                "probe_correct": int((p == y).sum()),
                "resnet_seed0_correct": 120,
                "b": b, "c": c, "p": round(p_comb, 4),
                "discordant": b + c, "flips": flips,
            }
            print(f"{tag} C={int(C)}: probe {(p==y).sum()}/138 "
                  f"b/c={b}/{c} p={p_comb:.4f} n_flip_classes={len(flips)}",
                  flush=True)

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("WROTE", OUT, "new MD5", md5(OUT))


if __name__ == "__main__":
    main()
