"""
Merge the per-GPU grouped-few-shot checkpoints into the canonical checkpoint + final JSON.

Why: wave2 runs two concurrent processes (GPU0: K=1/2/5, GPU1: K=10) on SEPARATE ckpt files
(whole-dict rewrite race — a shared file would clobber the other process's cells). This
merge unions both into the canonical file and writes the final aggregate JSON. Idempotent:
safe to run before/after either side finishes (partial merges are fine; the final run
happens right before wave3, when both sides are done).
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
import os
import sys
import json

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "gfs", os.path.join(REPO, "scripts", "experiments", "grouped_fewshot_canonical_20261213.py"))
gfs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gfs)

GPU_CKPTS = ["data/.ckpt_gfs_20261213_gpu0.json", "data/.ckpt_gfs_20261213_gpu1.json"]
CANON_CKPT = "data/.ckpt_grouped_fewshot_canonical_20261213.json"
FINAL_OUT = "results/grouped_fewshot_canonical_20261213.json"
SEEDS = [0, 1, 2]

merged = {"completed": {}}
n_src = 0
for rel in GPU_CKPTS:
    p = os.path.join(REPO, rel)
    if os.path.exists(p):
        with open(p) as f:
            ck = json.load(f)
        merged["completed"].update(ck.get("completed", {}))
        n_src += 1

# union with any pre-existing canonical ckpt (e.g. the original canary cell)
if os.path.exists(os.path.join(REPO, CANON_CKPT)):
    with open(os.path.join(REPO, CANON_CKPT)) as f:
        merged["completed"].update(json.load(f).get("completed", {}))

tmp = os.path.join(REPO, CANON_CKPT + ".tmp")
with open(tmp, "w") as f:
    json.dump(merged, f, indent=2, ensure_ascii=False)
os.replace(tmp, os.path.join(REPO, CANON_CKPT))

ck = {"completed": merged["completed"]}
arms_present = sorted({r["arm"] for r in ck["completed"].values()})
ks_present = sorted({r["K"] for r in ck["completed"].values()})
aggregates = [a for k in ks_present
              for a in [gfs.aggregate(ck, k, arm, SEEDS) for arm in arms_present]
              if a is not None]
out = {
    "date": gfs.time.strftime("%Y-%m-%d"),
    "purpose": "P0.1 minimum decision-rule replication: canonical K-shot recipe under "
               "source-leaf-grouped 5-fold (REVIVAL_PLAN P0.1). Union of per-GPU runs "
               "(gpu0: K=1/2/5; gpu1: K=10) — see scripts/merge_gfs_20261213.py.",
    "protocol": gfs.aggregate.__doc__ or "see scripts/grouped_fewshot_canonical_20261213.py",
    "n_completed_cells": len(ck["completed"]),
    "aggregates": aggregates,
    "expected_full_grid": {"arms": ["dfn_clip", "laion2b", "resnet18"],
                           "K": [1, 2, 5, 10], "folds": 5, "seeds": 3,
                           "n_cells": 4 * 3 * 5 * 3},
}
with open(os.path.join(REPO, FINAL_OUT), "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(f"merged {n_src} per-GPU ckpts -> {len(merged['completed'])} cells total")
for a in aggregates:
    print(f"  {a['arm']:9s} K={a['K']:<2d} mean={a['mean']*100:.2f}% +/- {a['std']*100:.2f} (n={a['n_runs']})")
expected = 4 * 3 * 5 * 3
if len(merged["completed"]) < expected:
    print(f"  NOTE: {len(merged['completed'])}/{expected} cells — wave2 still in progress "
          f"(re-run this merge after both sides finish)")
else:
    print(f"  COMPLETE: {expected}/{expected} cells")
