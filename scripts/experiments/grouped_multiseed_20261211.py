"""
Multi-seed grouped source-leaf replication (2026-12-11).

Why this exists
---------------
The 2026-12-11 canonical grouped runs are single-seed (seed 0) per fold for the
CLIP arms and ConvNeXt-tiny (results/grouped_finetune_clip_canonical_20261205.json,
results/grouped_convnext_tiny_canonical_20261205.json), while the grouped ResNet-18
reference is a per-fold 9-config HPO with a 15-seed stage-2 mean
(results/resnet_grouped5fold_20261205.json). The headline-adjacent claim
"LAION-2B is statistically indistinguishable from ConvNeXt-tiny" therefore
rests on two single-seed runs with no seed-level variance. This script adds
seeds 1-3 for the CLIP arms (canonical recipe), ConvNeXt-tiny (canonical
recipe), and ResNet-18 (per-fold HPO-selected config from the existing run),
enabling (fold, seed)-level paired comparisons.

Protocols are UNCHANGED from the canonical scripts; only the seed varies.
Resumable via checkpoint. Output: results/grouped_multiseed_20261211.json
Checkpoint:   data/.ckpt_grouped_multiseed_20261211.json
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
import time
import argparse

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import resnet_grouped5fold_20261205 as r18mod          # make_fold_split, run_one, CLASS_TO_IDX
import grouped_finetune_clip_canonical_20261205 as clipmod
import grouped_convnext_canonical_20261205 as cxmod

DEVICE = clipmod.DEVICE
NEW_SEEDS = [1, 2, 3]
OUT = os.path.join(REPO, "results/grouped_multiseed_20261211.json")
CKPT = os.path.join(REPO, "data/.ckpt_grouped_multiseed_20261211.json")


def save_ckpt(ckpt):
    tmp = CKPT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ckpt, f, indent=2)
    os.replace(tmp, CKPT)


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT) as f:
            return json.load(f)
    return {"completed": {}}


def load_resnet_best_configs():
    with open(os.path.join(REPO, "results/resnet_grouped5fold_20261205.json")) as f:
        d = json.load(f)
    cfgs = []
    for fold in d["folds"]:
        lr, ep = [float(x.split("=")[1]) for x in fold["best_config"].split(",")]
        cfgs.append((lr, int(ep)))
    return cfgs, d["summary"]["per_fold"]


def paired_stats(a, b, note):
    """Paired stats over matched (fold, seed) pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t, p = stats.ttest_1samp(d, 0.0)
    rng = np.random.RandomState(20261211)
    boots = [float((a[idx] - b[idx]).mean()) * 100
             for idx in (rng.choice(len(a), size=len(a), replace=True) for _ in range(10000))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_pairs": int(len(d)),
        "mean_gap_pp": round(float(d.mean()) * 100, 3),
        "sd_gap_pp": round(float(d.std(ddof=1)) * 100, 3),
        "t": round(float(t), 3), "df": int(len(d) - 1),
        "p_two_sided": round(float(p), 5),
        "bootstrap_ci95_pp": [round(lo, 3), round(hi, 3)],
        "bootstrap_note": "Pair-resampling bootstrap over (fold, seed) pairs, B=10000, seed=20261211; descriptive (5 folds share ~80% training data).",
        "note": note,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="convnext_tiny,resnet18,laion2b,dfn_clip",
                    help="comma list; order = execution order")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    items, folds = r18mod.make_fold_split()
    r18_cfgs, r18_seed0_per_fold = load_resnet_best_configs()
    n_folds = len(folds)
    print(f"Device: {DEVICE}; folds: {n_folds}; new seeds: {NEW_SEEDS}", flush=True)

    ckpt = load_ckpt()
    results = {"completed": {}}

    def record(arm, fold, seed, test_acc, extra=None):
        key = f"{arm}:fold{fold}:seed{seed}"
        rec = {"arm": arm, "fold": fold, "seed": seed, "test": round(float(test_acc), 4)}
        if extra:
            rec.update(extra)
        ckpt["completed"][key] = rec
        save_ckpt(ckpt)
        return rec

    def get(arm, fold, seed):
        rec = ckpt["completed"].get(f"{arm}:fold{fold}:seed{seed}")
        return rec["test"] if rec else None

    # ---------------- ConvNeXt-tiny (canonical recipe) ----------------
    if "convnext_tiny" in arms:
        for seed in NEW_SEEDS:
            cxmod.SEED = seed  # run_fold reads module-level SEED
            for fold, f in enumerate(folds):
                if get("convnext_tiny", fold, seed) is not None:
                    continue
                tr = DataLoader(cxmod.SimpleDataset(cxmod.to_items(f["fit"], items), cxmod.TRAIN_TRANSFORM),
                                32, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=cxmod.worker_init_fn)
                va = DataLoader(cxmod.SimpleDataset(cxmod.to_items(f["val"], items), cxmod.EVAL_TRANSFORM),
                                32, num_workers=4, pin_memory=True, worker_init_fn=cxmod.worker_init_fn)
                te = DataLoader(cxmod.SimpleDataset(cxmod.to_items(f["test"], items), cxmod.EVAL_TRANSFORM),
                                32, num_workers=4, pin_memory=True, worker_init_fn=cxmod.worker_init_fn)
                t0 = time.time()
                model = cxmod.ConvNeXtBaseline(16).to(DEVICE)
                val_acc, test_acc = cxmod.run_fold(model, tr, va, te)
                record("convnext_tiny", fold, seed, test_acc,
                       {"val": round(float(val_acc), 4), "elapsed_s": round(time.time() - t0, 1)})
                print(f"[convnext_tiny] seed{seed} fold{fold}: val={val_acc*100:.2f}% test={test_acc*100:.2f}%", flush=True)
                del model
                torch.cuda.empty_cache()

    # ---------------- ResNet-18 (per-fold HPO config, seeds 1-3) ----------------
    if "resnet18" in arms:
        for fold, f in enumerate(folds):
            lr, ep = r18_cfgs[fold]
            tr = DataLoader(r18mod.SimpleDataset(
                [(os.path.join(REPO, "data/tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["fit"]],
                r18mod.TRAIN_TRANSFORM), 32, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=r18mod.worker_init_fn)
            va = DataLoader(r18mod.SimpleDataset(
                [(os.path.join(REPO, "data/tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["val"]],
                r18mod.EVAL_TRANSFORM), 32, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=r18mod.worker_init_fn)
            te = DataLoader(r18mod.SimpleDataset(
                [(os.path.join(REPO, "data/tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["test"]],
                r18mod.EVAL_TRANSFORM), 32, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=r18mod.worker_init_fn)
            for seed in NEW_SEEDS:
                if get("resnet18", fold, seed) is not None:
                    continue
                t0 = time.time()
                val_acc, test_acc = r18mod.run_one(lr, ep, seed, tr, va, te)
                record("resnet18", fold, seed, test_acc,
                       {"val": round(float(val_acc), 4), "config": f"lr={lr},ep={ep}",
                        "elapsed_s": round(time.time() - t0, 1)})
                print(f"[resnet18] seed{seed} fold{fold}: val={val_acc*100:.2f}% test={test_acc*100:.2f}% ({lr},{ep}ep)", flush=True)

    # ---------------- CLIP arms (canonical recipe) ----------------
    for name in ["laion2b", "dfn_clip"]:
        if name not in arms:
            continue
        model, head, preprocess = clipmod.build_model(os.path.join(REPO, clipmod.CKPTS[name]))
        vis_params = [p for p in model.visual.parameters() if p.requires_grad]
        pretrained_visual = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}
        for seed in NEW_SEEDS:
            clipmod.SEED = seed  # run_one reads module-level SEED
            for fold, f in enumerate(folds):
                if get(name, fold, seed) is not None:
                    continue
                tr = DataLoader(clipmod.SimpleDataset(
                    [(os.path.join(REPO, "data/tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["fit"]],
                    clipmod.CLIP_TRAIN_TF), 32, shuffle=True, num_workers=4, pin_memory=True)
                va = DataLoader(clipmod.SimpleDataset(
                    [(os.path.join(REPO, "data/tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["val"]],
                    preprocess), 32, shuffle=False, num_workers=4, pin_memory=True)
                te = DataLoader(clipmod.SimpleDataset(
                    [(os.path.join(REPO, "data/tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["test"]],
                    preprocess), 32, shuffle=False, num_workers=4, pin_memory=True)
                t0 = time.time()
                best_val, best_test, best_ep = clipmod.run_one(
                    model, head, vis_params, pretrained_visual, tr, va, te)
                record(name, fold, seed, best_test,
                       {"val": round(float(best_val), 4), "best_epoch": best_ep,
                        "elapsed_s": round(time.time() - t0, 1)})
                print(f"[{name}] seed{seed} fold{fold}: val={best_val*100:.2f}% test={best_test*100:.2f}%", flush=True)

    # ---------------- Assemble + paired analysis ----------------
    # Seed-0 references: single-run CLIP/ConvNeXt (2026-12-11) + 15-seed-mean ResNet-18 (2026-12-05).
    with open(os.path.join(REPO, "results/grouped_finetune_clip_canonical_20261205.json")) as f:
        s0clip = json.load(f)
    with open(os.path.join(REPO, "results/grouped_convnext_tiny_canonical_20261205.json")) as f:
        s0cx = json.load(f)
    seed0 = {
        "dfn_clip": [r["best_test"] for r in s0clip["arms"]["dfn_clip"]["folds"]],
        "laion2b": [r["best_test"] for r in s0clip["arms"]["laion2b"]["folds"]],
        "convnext_tiny": s0cx["accs"],
        "resnet18": r18_seed0_per_fold,  # 15-seed stage-2 mean per fold
    }

    all_arms = ["dfn_clip", "laion2b", "convnext_tiny", "resnet18"]
    per_fold_mean = {}
    for arm in all_arms:
        fm = []
        for fold in range(n_folds):
            vals = [seed0[arm][fold]] + [get(arm, fold, s) for s in NEW_SEEDS]
            vals = [v for v in vals if v is not None]
            fm.append(round(float(np.mean(vals)), 4) if vals else None)
        per_fold_mean[arm] = fm

    out = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "purpose": ("Multi-seed (seeds 1-3 added to seed 0) grouped source-leaf replication for the "
                    "canonical CLIP arms, ConvNeXt-tiny, and ResNet-18 (per-fold HPO config). "
                    "Closes the single-seed weakness of the 2026-12-11 LAION-vs-ConvNeXt tie claim."),
        "grouping_key": "(label, IMG_NNNN); TV prefix excluded; StratifiedGroupKFold seed 42",
        "seeds_new": NEW_SEEDS,
        "seed0_reference": seed0,
        "seed0_reference_note": ("dfn_clip/laion2b/convnext_tiny: single-run seed 0 from "
                                 "grouped_*_canonical_20261205.json; resnet18: 15-seed stage-2 HPO mean per fold."),
        "runs": list(ckpt["completed"].values()),
        "per_fold_mean_incl_seed0": per_fold_mean,
    }

    def pairs(arm_a, arm_b):
        A, B = [], []
        for fold in range(n_folds):
            for seed in NEW_SEEDS:
                a, b = get(arm_a, fold, seed), get(arm_b, fold, seed)
                if a is not None and b is not None:
                    A.append(a); B.append(b)
        return paired_stats(A, B, f"{arm_a} minus {arm_b}, seeds 1-3, matched (fold, seed) pairs")

    out["paired_seeds_1_3"] = {
        "laion2b_vs_convnext_tiny": pairs("laion2b", "convnext_tiny"),
        "dfn_clip_vs_convnext_tiny": pairs("dfn_clip", "convnext_tiny"),
        "laion2b_vs_resnet18": pairs("laion2b", "resnet18"),
        "dfn_clip_vs_resnet18": pairs("dfn_clip", "resnet18"),
        "convnext_tiny_vs_resnet18": pairs("convnext_tiny", "resnet18"),
    }

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n=== SUMMARY (per-fold mean incl. seed 0) ===", flush=True)
    for arm in all_arms:
        fm = per_fold_mean[arm]
        if all(v is not None for v in fm):
            print(f"  {arm}: {np.mean(fm)*100:.2f}% over {n_folds} folds", flush=True)
    for k, v in out["paired_seeds_1_3"].items():
        print(f"  {k}: {v['mean_gap_pp']:+.2f}pp, 95% CI [{v['bootstrap_ci95_pp'][0]:+.2f}, "
              f"{v['bootstrap_ci95_pp'][1]:+.2f}], p={v['p_two_sided']}", flush=True)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
