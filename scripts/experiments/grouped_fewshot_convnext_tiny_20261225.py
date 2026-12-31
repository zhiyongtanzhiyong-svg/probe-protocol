"""ConvNeXt-tiny arm of the grouped few-shot escalation.

Why this exists
---------------
The controlled-comparison escalation
prescribes: fix K=5, run both splits under an identical recipe/support draw for
DFN / LAION / ResNet-18.
The same-recipe two-split control (same_recipe_split_control_20261224.json, fa62f78)
confirmed the grouped DFN<ResNet-18 flip HOLDS under an identical recipe on both
splits (K=5 and K=10), so the trigger condition is met. This script adds the
missing ConvNeXt-tiny arm to the grouped few-shot comparison.

Design (isolates the backbone variable)
---------------------------------------
Reuses the EXACT training loop of grouped_fewshot_canonical_20261213.run_cell
(same folds, same support draw kshot_subset_idx(fit_labels, K, seed+500), same
seeds, same best-val selection, same optimizer structure) and changes ONLY the
backbone: torchvision ConvNeXt-tiny (IMAGENET1K_V1) with the final classifier
Linear replaced (classifier[2]), mirroring make_resnet18_arm:
  * body (backbone) lr = 3e-4, head (classifier[2]) lr = 1e-3 wd = 0
  * AdamW wd=0.01, CosineAnnealingLR T_max=30, batch 32, AMP, grad-clip 1.0
  * 30 epochs, val every epoch, test once at best-val
This makes ConvNeXt-tiny directly comparable to the archived resnet18 grouped
few-shot rows (same recipe, different CNN backbone) and to the DFN/LAION arms.

Scope: K=5 and K=10 (the flip region; matches the same-recipe control's K range
and the escalation's "扩展到 K=10"). K=1/2 (where CLIP leads, no flip) can
be added by extending --k if a complete row is wanted.

Relation to "同规模内部搜索": this arm uses the canonical single-config recipe
(matching the resnet18 grouped few-shot rows). A matched 9-config internal search
for ConvNeXt-tiny (the "同规模内部搜索" clause) is the natural extension if a
search-matched comparison is required; it is NOT run here to keep the unit bounded
and the backbone-vs-ResNet-18 contrast clean.

Output: results/grouped_fewshot_convnext_tiny_20261225.json
Checkpoint: data/.ckpt_grouped_fewshot_convnext_tiny_20261225.json (resume-safe)
Run (GPU host):
  python3 scripts/experiments/grouped_fewshot_convnext_tiny_20261225.py --canary
  python3 scripts/experiments/grouped_fewshot_convnext_tiny_20261225.py --k 5
  python3 scripts/experiments/grouped_fewshot_convnext_tiny_20261225.py --k 10
"""

# === probe-protocol standard path header (layout v2; see scripts/README.md) ===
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
import torch.nn as nn
import torchvision
import torchvision.models as TVM

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

# Reuse the archived grouped few-shot machinery verbatim (run_cell, folds, support
# draw, aggregation) so the training-loop semantics are IDENTICAL to the existing arms.
import grouped_fewshot_canonical_20261213 as G                # noqa: E402

OUT = os.path.join(REPO, "results", "grouped_fewshot_convnext_tiny_20261225.json")
CKPT = os.path.join(REPO, "data", ".ckpt_grouped_fewshot_convnext_tiny_20261225.json")
ARM = "convnext_tiny"


def make_convnext_tiny_arm():
    """Mirror of G.make_resnet18_arm with backbone swapped to ConvNeXt-tiny.

    Only the final classifier Linear (classifier[2]) is replaced; the rest of the
    pretrained backbone is restored to its ImageNet-1k init before every run
    (independent-seed guard, identical to the resnet18/CLIP arms).
    """
    m = TVM.convnext_tiny(weights=TVM.ConvNeXt_Tiny_Weights.IMAGENET1K_V1).to(G.DEVICE)
    in_dim = m.classifier[2].in_features
    m.classifier[2] = nn.Linear(in_dim, G.NC).to(G.DEVICE)
    pre = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()
           if not k.startswith("classifier.2")}
    body = [p for n, p in m.named_parameters() if not n.startswith("classifier.2")]

    def fwd(img):
        return m(img)

    def train_mode():
        m.train()

    def eval_mode():
        m.eval()

    def restore():
        m.load_state_dict(pre, strict=False)
        nn.init.kaiming_uniform_(m.classifier[2].weight, a=5)
        nn.init.zeros_(m.classifier[2].bias)

    def param_groups():
        return [{"params": body, "lr": G.RN18_LR},
                {"params": [m.classifier[2].weight, m.classifier[2].bias],
                 "lr": G.CLIP_HEAD_LR, "weight_decay": 0.0}]

    def clip_params():
        return body + [m.classifier[2].weight, m.classifier[2].bias]

    return (fwd, train_mode, eval_mode, restore, param_groups, clip_params,
            G.TRAIN_TRANSFORM, G.EVAL_TRANSFORM)


def _install_arm():
    """Bind the ConvNeXt-tiny arm into grouped_fewshot_canonical's run_cell globals."""
    (G.fwd, G.train_mode, G.eval_mode, G.restore, G.param_groups,
     G.clip_params, G.train_tf, G.eval_tf) = make_convnext_tiny_arm()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True, help="few-shot K (5 or 10; 1/2 allowed)")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per fold (0..seeds-1)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--canary", action="store_true",
                    help="fold 0, seed 0 only — exercises the REAL run_cell path")
    a = ap.parse_args()

    seeds = [0] if a.canary else list(range(a.seeds))
    ck = G._load_ckpt(a.ckpt) or {"completed": {}}
    _install_arm()
    t0 = time.time()
    print(f"===== arm={ARM} K={a.k} seeds={seeds} "
          f"{'(CANARY)' if a.canary else ''} =====", flush=True)
    if a.canary:
        G.run_cell(ARM, a.k, seeds, ck, a.ckpt, only_fold=0, only_seeds=[0])
    else:
        G.run_cell(ARM, a.k, seeds, ck, a.ckpt)

    # Aggregate over ALL K present in the checkpoint (not just this invocation's K),
    # so the K=10 run does not clobber the K=5 aggregate written earlier.
    ks_present = sorted({r["K"] for r in ck["completed"].values() if r["arm"] == ARM})
    aggs = [g for k in ks_present
            for g in [G.aggregate(ck, k, ARM, list(range(a.seeds)))] if g is not None]
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "purpose": "ConvNeXt-tiny arm of the grouped few-shot escalation. "
                   ""
                   "Trigger met: same_recipe_split_control_20261224.json (fa62f78) confirmed the "
                   "grouped DFN<ResNet-18 flip holds under an identical recipe on both splits. "
                   "Adds ConvNeXt-tiny (strongest grouped CNN baseline, full-data 91.84%) to the "
                   "grouped few-shot comparison to test whether the flip generalizes beyond ResNet-18.",
        "protocol": {
            "folds": "StratifiedGroupKFold(5, seed 42) over all 1571 TPDD images; group key "
                     "(class, IMG-n); per fold fit/val/test by whole source-leaf groups "
                     "(grouped_fewshot_canonical_20261205)",
            "support_draw": "kshot_subset_idx(fit_pool_labels, K, seed+500) — same function/offset "
                            "as the grouped few-shot archive and same_recipe_split_control",
            "recipe": "ConvNeXt-tiny IMAGENET1K_V1, final classifier Linear replaced; body lr=3e-4, "
                      "head(classifier[2]) lr=1e-3 wd=0; AdamW wd=0.01, cosine T_max=30, batch 32, "
                      "AMP, grad-clip 1.0, 30ep, best-val epoch selection, test once at best-val "
                      "(EXACT mirror of the resnet18 grouped few-shot arm; only backbone differs)",
            "selection": "best-val epoch (val every epoch); test once at best-val",
            "seeds_per_fold": a.seeds,
            "scope_note": "K=5/10 (flip region, matches same_recipe_split_control + escalation). "
                          "Canonical single-config recipe (not a 9-config search); the "
                          "'同规模内部搜索' clause is a separate matched-search extension if required.",
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "n_completed_cells": len(ck["completed"]),
        "aggregates": aggs,
        "elapsed_s_total": round(time.time() - t0, 1),
    }
    tmp_out = a.out + ".tmp"
    with open(tmp_out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.replace(tmp_out, a.out)  # atomic: a power cut mid-write leaves the previous file intact
    print(f"\nsaved {a.out} ({len(ck['completed'])} completed cells)", flush=True)
    for g in aggs:
        print(f"  {g['arm']} K={g['K']} mean={g['mean']*100:.2f}% +/- {g['std']*100:.2f} "
              f"(n={g['n_runs']}) per_fold={ {k: round(v*100,2) for k,v in g['per_fold_mean'].items()} }",
              flush=True)


if __name__ == "__main__":
    main()