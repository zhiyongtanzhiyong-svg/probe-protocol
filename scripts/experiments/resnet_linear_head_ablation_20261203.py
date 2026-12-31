"""
F4 ablation: ResNet-18 MLP head vs standard linear head (K-shot, TPDD).

Ablation rationale: the MLP head (512→512→L2Norm→256→ReLU→Dropout(0.2)→16)
is non-standard for a 12M-param CNN and may be disadvantageous in few-shot.
Ablation: replace with nn.Linear(512, 16).

Protocol: same as legacy single-config (lr=3e-4, bs=32, 30ep, AdamW wd=0.01,
cosine, best-val selection). K={1,5,10}, n=5 seeds.

Output: results/resnet_linear_head_ablation_20261203.json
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
import torchvision.models
from torch.utils.data import DataLoader, Dataset

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from dataset import TPDDDataset, TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn  # noqa: E402
from model_zoo import ResNetBaseline, ResNetEncoder, set_seed  # noqa: E402
from coop_experiment import kshot_subset_idx  # noqa: E402

NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_OFFSET = 500
VAL_EVERY = 10


class ResNetLinearHead(nn.Module):
    """ResNet-18 with a standard single linear head (the ablation condition).
    
    Same encoder as ResNetBaseline (backbone + 512-dim projection + L2 norm)
    but replaces the MLP classifier with a single Linear(512, num_classes).
    """

    def __init__(self, num_classes=16):
        super().__init__()
        self.enc = ResNetEncoder(512, 'resnet18')
        self.head = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.head(self.enc(x))


class IndexSubset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[int(self.indices[i])]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = tot = 0
    for batch in loader:
        logits = model(batch["image"].to(DEVICE, non_blocking=True))
        pred = logits.argmax(1)
        lab = batch["label"].to(DEVICE, non_blocking=True)
        correct += int((pred == lab).sum())
        tot += int(lab.numel())
    return correct / max(tot, 1)


def run_one(K, head_type, seed, n_seeds):
    set_seed(seed)
    train_full = TPDDDataset("train", transform=TRAIN_TRANSFORM)
    val_full = TPDDDataset("validation", transform=EVAL_TRANSFORM)
    test_full = TPDDDataset("test", transform=EVAL_TRANSFORM)
    labels = np.asarray(train_full.label_ids)

    idx = kshot_subset_idx(labels, K, seed + SEED_OFFSET)
    sub = IndexSubset(train_full, idx)
    train_dl = DataLoader(sub, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    val_dl = DataLoader(val_full, batch_size=64, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_full, batch_size=64, shuffle=False, num_workers=0)

    if head_type == "mlp":
        model = ResNetBaseline(num_classes=NC).to(DEVICE)
    else:
        model = ResNetLinearHead(num_classes=NC).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    crit = nn.CrossEntropyLoss()
    best_val, best_test = -1.0, -1.0
    t0 = time.time()

    for ep in range(30):
        model.train()
        for batch in train_dl:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(batch["image"].to(DEVICE, non_blocking=True)),
                        batch["label"].to(DEVICE, non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        if (ep + 1) % VAL_EVERY == 0 or ep == 29:
            val_acc = evaluate(model, val_dl)
            if val_acc > best_val:
                best_val = val_acc
                best_test = evaluate(model, test_dl)

    return {"seed": seed, "best_val": round(float(best_val), 4),
            "test": round(float(best_test), 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(REPO, "results/resnet_linear_head_ablation_20261203.json"))
    args = ap.parse_args()

    t0 = time.time()
    results = {"date": time.strftime("%Y-%m-%d"),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__,
               "protocol": "lr=3e-4, bs=32, 30ep, AdamW(wd=0.01), cosine, best-val",
               "K_values": [1, 5, 10],
               "n_seeds": args.n_seeds,
               "results": {}}

    for K in [1, 5, 10]:
        mlp_runs = [run_one(K, "mlp", s, args.n_seeds) for s in range(args.n_seeds)]
        lin_runs = [run_one(K, "linear", s, args.n_seeds) for s in range(args.n_seeds)]

        mlp_accs = [r["test"] for r in mlp_runs]
        lin_accs = [r["test"] for r in lin_runs]

        results["results"][f"K={K}"] = {
            "mlp_head": {
                "accs": [round(a, 4) for a in mlp_accs],
                "mean": round(float(np.mean(mlp_accs)), 4),
                "std": round(float(np.std(mlp_accs, ddof=1)), 4),
                "runs": mlp_runs,
            },
            "linear_head": {
                "accs": [round(a, 4) for a in lin_accs],
                "mean": round(float(np.mean(lin_accs)), 4),
                "std": round(float(np.std(lin_accs, ddof=1)), 4),
                "runs": lin_runs,
            },
            "delta_pp": round((float(np.mean(lin_accs)) - float(np.mean(mlp_accs))) * 100, 2),
        }
        print(f"K={K}: MLP={np.mean(mlp_accs)*100:.1f}%  Linear={np.mean(lin_accs)*100:.1f}%  "
              f"delta={results['results'][f'K={K}']['delta_pp']:+.1f}pp", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
