"""
F6 fix: Linear-head ResNet-18 K-shot under the matched 9-config budget (TPDD).

Why this exists
---------------
The head-ablation uses the MLP head as the primary baseline and calls it
"more conservative." It is correctly noted that for the
CLIP-leads claim, the linear head gives CLIP a LARGER lead, so using the MLP
head as primary actually makes the CLIP lead look smaller. To resolve this, we
run the linear-head ResNet-18 under the identical matched-budget protocol and
report both.

Protocol (identical to resnet_kshot_matched_budget.py, only the head changes)
-----------------------------------------------------------------------------
* Support indices: coop_experiment.kshot_subset_idx(y, K, seed+500)
* Stage 1: all 9 configs (3 LR x 3 epochs), n=3 seeds (0,1,2). Score = mean best-VAL.
* Stage 2: winner re-run with n=15 seeds (0..14).
* Validation every 10 epochs; test evaluated at best-val epoch only.
* Head: nn.Linear(512, NC) — no MLP, no dropout.

Output: data/resnet_linear_head_kshot_{K}_20261204.json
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

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from dataset import TPDDDataset, TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn  # noqa: E402
from model_zoo import ResNetEncoder, set_seed  # noqa: E402
from coop_experiment import kshot_subset_idx  # noqa: E402

NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_OFFSET = 500
VAL_EVERY = 10

# 9 configurations — identical to resnet_kshot_matched_budget.py
LR_GRID = [3e-4, 1e-3, 3e-3]
EPOCH_GRID = [30, 100, 300]


class LinearHeadResNet(nn.Module):
    """ResNet-18 with a single linear classification head (no MLP)."""
    def __init__(self, num_classes, backbone='resnet18'):
        super().__init__()
        self.enc = ResNetEncoder(512, backbone)
        self.clf = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.clf(self.enc(x))


class IndexSubset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[int(self.indices[i])]


def build_model(num_classes=NC):
    model = LinearHeadResNet(num_classes).to(DEVICE)
    preprocess = EVAL_TRANSFORM
    return model, preprocess


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            lab = batch["label"].to(device, non_blocking=True)
            pred = model(img).argmax(1)
            correct += (pred == lab).sum().item()
            total += lab.size(0)
    return correct / total


def train_one(model, train_dl, val_dl, test_dl, lr, epochs, seed):
    set_seed(seed)
    # Re-initialize for each run
    nn.init.kaiming_uniform_(model.clf.weight, a=np.sqrt(5))
    nn.init.zeros_(model.clf.bias)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    best_val = -1.0
    best_test = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        for batch in train_dl:
            img = batch["image"].to(DEVICE, non_blocking=True)
            lab = batch["label"].to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = crit(model(img), lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if (ep + 1) % VAL_EVERY == 0 or ep == epochs - 1:
            scheduler.step()
            val_acc = evaluate(model, val_dl, DEVICE)
            if val_acc > best_val:
                best_val = val_acc
                best_test = evaluate(model, test_dl, DEVICE)
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(DEVICE)

    return best_test, best_val


def run_k(K, seeds_stage1, seeds_stage2, out_path):
    t0 = time.time()
    train_ds = TPDDDataset('train', transform=TRAIN_TRANSFORM)
    val_ds = TPDDDataset('validation', transform=EVAL_TRANSFORM)
    test_ds = TPDDDataset('test', transform=EVAL_TRANSFORM)

    y_train = np.array([train_ds.name_to_idx[l] for l in train_ds.class_labels])

    print(f"=== K={K} ===", flush=True)
    print(f"Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}", flush=True)

    # Stage 1: 9 configs x 3 seeds
    # PROTOCOL: Selection is on VALIDATION ONLY (mean best-VAL across 3 seeds).
    stage1_val_scores = {}
    stage1_test_scores = {}  # recorded but NOT used for selection
    for lr in LR_GRID:
        for ep in EPOCH_GRID:
            key = f"lr={lr},ep={ep}"
            val_accs = []
            test_accs = []
            for seed in seeds_stage1:
                support_idx = kshot_subset_idx(y_train, K, seed + SEED_OFFSET)
                sub_ds = IndexSubset(train_ds, support_idx)
                sub_dl = DataLoader(sub_ds, batch_size=32, shuffle=True,
                                    num_workers=2, worker_init_fn=worker_init_fn)
                val_dl = DataLoader(val_ds, batch_size=64, shuffle=False,
                                    num_workers=2, worker_init_fn=worker_init_fn)
                test_dl = DataLoader(test_ds, batch_size=64, shuffle=False,
                                     num_workers=2, worker_init_fn=worker_init_fn)

                model = LinearHeadResNet(NC).to(DEVICE)
                test_acc, val_acc = train_one(model, sub_dl, val_dl, test_dl, lr, ep, seed)
                val_accs.append(val_acc)
                test_accs.append(test_acc)
                print(f"  {key} seed={seed}: val={val_acc*100:.1f}% test={test_acc*100:.1f}%", flush=True)
                del model
                torch.cuda.empty_cache()

            mean_val = float(np.mean(val_accs))
            mean_test = float(np.mean(test_accs))
            stage1_val_scores[key] = mean_val
            stage1_test_scores[key] = mean_test
            print(f"  {key}: mean_val={mean_val*100:.2f}% mean_test={mean_test*100:.2f}%", flush=True)

    # Select winner by mean best-VAL (canonical protocol: "Score = mean best-VAL accuracy")
    winner = max(stage1_val_scores, key=stage1_val_scores.get)
    print(f"  Winner (by val): {winner} (val={stage1_val_scores[winner]*100:.2f}%, test={stage1_test_scores[winner]*100:.2f}%)", flush=True)

    # Stage 2: winner with 15 seeds
    lr_w = float(winner.split(',')[0].split('=')[1])
    ep_w = int(winner.split(',')[1].split('=')[1])

    accs_15 = []
    for seed in seeds_stage2:
        support_idx = kshot_subset_idx(y_train, K, seed + SEED_OFFSET)
        sub_ds = IndexSubset(train_ds, support_idx)
        sub_dl = DataLoader(sub_ds, batch_size=32, shuffle=True,
                            num_workers=2, worker_init_fn=worker_init_fn)
        val_dl = DataLoader(val_ds, batch_size=64, shuffle=False,
                            num_workers=2, worker_init_fn=worker_init_fn)
        test_dl = DataLoader(test_ds, batch_size=64, shuffle=False,
                             num_workers=2, worker_init_fn=worker_init_fn)

        model = LinearHeadResNet(NC).to(DEVICE)
        test_acc, val_acc = train_one(model, sub_dl, val_dl, test_dl, lr_w, ep_w, seed)
        accs_15.append(test_acc)
        print(f"  Stage2 seed={seed}: val={val_acc*100:.1f}% test={test_acc*100:.1f}%", flush=True)
        del model
        torch.cuda.empty_cache()

    mean_15 = float(np.mean(accs_15))
    std_15 = float(np.std(accs_15, ddof=1))
    result = {
        "K": K,
        "head": "linear (nn.Linear(512, 16))",
        "backbone": "ResNet-18 (ImageNet-pretrained)",
        "protocol": "matched 9-config budget (3 LR x 3 epochs), 15 seeds",
        "stage1_val_scores": {k: round(v * 100, 2) for k, v in stage1_val_scores.items()},
        "stage1_test_scores": {k: round(v * 100, 2) for k, v in stage1_test_scores.items()},
        "winner": winner,
        "stage2_mean_pct": round(mean_15 * 100, 1),
        "stage2_std_pct": round(std_15 * 100, 1),
        "per_seed_test_acc_pct": [round(a * 100, 1) for a in accs_15],
        "n_seeds": len(seeds_stage2),
        "elapsed_s": round(time.time() - t0, 1),
        "note": "F6 fix: linear head instead of MLP head. Protocol identical to resnet_kshot_matched_budget.py.",
    }
    json.dump(result, open(out_path, 'w'), indent=2)
    print(f"\nK={K}: {mean_15*100:.1f}+/-{std_15*100:.1f}% ({len(seeds_stage2)} seeds) "
          f"winner={winner} elapsed={result['elapsed_s']}s", flush=True)
    print(f"Saved: {out_path}\n", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--seeds-stage1", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seeds-stage2", type=int, nargs="+", default=list(range(15)))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "data"))
    args = ap.parse_args()

    print(f"Linear-head ResNet-18 K-shot (F6 fix)", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'CPU'}", flush=True)
    print(f"K values: {args.K}", flush=True)
    print(f"Stage 1 seeds: {args.seeds_stage1}", flush=True)
    print(f"Stage 2 seeds: {args.seeds_stage2} (n={len(args.seeds_stage2)})", flush=True)
    print(f"Grid: LR={LR_GRID} x EPOCH={EPOCH_GRID} ({len(LR_GRID)*len(EPOCH_GRID)} configs)", flush=True)
    print(f"Head: nn.Linear(512, {NC}) [linear, no MLP]", flush=True)
    print("=" * 60, flush=True)

    results = []
    for K in args.K:
        out = os.path.join(args.out_dir, f"resnet_linear_head_kshot_{K}_20261204.json")
        r = run_k(K, args.seeds_stage1, args.seeds_stage2, out)
        results.append(r)

    # Summary
    print("\n" + "=" * 60, flush=True)
    print("SUMMARY: Linear-head vs MLP-head ResNet-18", flush=True)
    print("=" * 60, flush=True)
    print(f"{'K':>3} | {'Linear-head':>12} | {'MLP-head (paper)':>16} | {'Delta':>8}", flush=True)
    print("-" * 50, flush=True)
    mlp_ref = {1: 40.4, 2: 52.5, 5: 64.9, 10: 74.6}  # from paper
    for r in results:
        K = r["K"]
        lin = r["stage2_mean_pct"]
        mlp = mlp_ref.get(K, None)
        delta = f"{lin-mlp:+.1f}" if mlp else "N/A"
        print(f"{K:>3} | {lin:>10.1f}% | {mlp:>14.1f}% | {delta:>8}", flush=True)


if __name__ == '__main__':
    main()
