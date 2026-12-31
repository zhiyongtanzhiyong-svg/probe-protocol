"""Grouped source-leaf replication of the canonical full-data ConvNeXt-tiny recipe."""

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
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from dataset import TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn
from model_zoo import set_seed
from resnet_grouped5fold_20261205 import make_fold_split, CLASS_TO_IDX

NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
EPOCHS = 30
BATCH = 32
LR = 3e-4
WD = 0.01


class ConvNeXtBaseline(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        import torchvision.models as tm
        self.backbone = tm.convnext_tiny(weights=tm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_dim = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.backbone(x)


def to_items(idx_list, items):
    return [(os.path.join(REPO, "data/tpdd", items[i][2], items[i][0]), items[i][1]) for i in idx_list]


class SimpleDataset(Dataset):
    def __init__(self, image_label_list, transform):
        self.items = image_label_list
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        full_path, label = self.items[i]
        img = Image.open(full_path).convert("RGB")
        img = self.transform(img)
        return {"image": img, "label": torch.tensor(CLASS_TO_IDX[label], dtype=torch.long)}


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    correct = total = 0
    for batch in loader:
        imgs = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        correct += (out.argmax(1) == labels).sum().item()
        total += len(labels)
    return correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for batch in loader:
        imgs = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE)
        out = model(imgs)
        correct += (out.argmax(1) == labels).sum().item()
        total += len(labels)
    return correct / max(total, 1)


def run_fold(model, train_dl, val_dl, test_dl):
    set_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    best_val, best_test = -1.0, -1.0
    for epoch in range(EPOCHS):
        train_one_epoch(model, train_dl, optimizer, criterion)
        scheduler.step()
        val_acc = evaluate(model, val_dl)
        if val_acc > best_val:
            best_val = val_acc
            best_test = evaluate(model, test_dl)
    return float(best_val), float(best_test)


def _save_ckpt(path, ckpt):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ckpt, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary", action="store_true")
    args = ap.parse_args()

    items, folds = make_fold_split()
    out_path = os.path.join(REPO, "results/grouped_convnext_tiny_canonical_20261205.json")
    ckpt_path = os.path.join(REPO, "data/.ckpt_grouped_convnext_tiny_canonical_20261205.json")
    t0 = time.time()

    if args.canary:
        fold = folds[0]
        train_dl = DataLoader(SimpleDataset(to_items(fold["fit"], items), TRAIN_TRANSFORM), batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        val_dl = DataLoader(SimpleDataset(to_items(fold["val"], items), EVAL_TRANSFORM), batch_size=BATCH, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        test_dl = DataLoader(SimpleDataset(to_items(fold["test"], items), EVAL_TRANSFORM), batch_size=BATCH, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        model = ConvNeXtBaseline(NC).to(DEVICE)
        val_acc, test_acc = run_fold(model, train_dl, val_dl, test_dl)
        print(f"[CANARY] convnext grouped fold0 val={val_acc*100:.2f}% test={test_acc*100:.2f}%")
        print(f"[DONE] canary elapsed={time.time()-t0:.1f}s")
        return

    accs = [None] * len(folds)
    for fi, fold in enumerate(folds):
        if accs[fi] is not None:
            print(f"fold {fi}: cached acc={accs[fi]*100:.2f}%")
            continue
        train_dl = DataLoader(SimpleDataset(to_items(fold["fit"], items), TRAIN_TRANSFORM), batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        val_dl = DataLoader(SimpleDataset(to_items(fold["val"], items), EVAL_TRANSFORM), batch_size=BATCH, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        test_dl = DataLoader(SimpleDataset(to_items(fold["test"], items), EVAL_TRANSFORM), batch_size=BATCH, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        model = ConvNeXtBaseline(NC).to(DEVICE)
        val_acc, test_acc = run_fold(model, train_dl, val_dl, test_dl)
        accs[fi] = test_acc
        print(f"fold {fi}: val={val_acc*100:.2f}% test={test_acc*100:.2f}%")
        _save_ckpt(ckpt_path, {"accs": accs, "seed": SEED, "epochs": EPOCHS, "protocol": "grouped canonical convnext_tiny"})
        del model
        torch.cuda.empty_cache()

    a = np.array(accs)
    mean_acc = float(a.mean())
    sd = float(a.std(ddof=1))

    r18_path = os.path.join(REPO, "results/resnet_grouped5fold_20261205.json")
    r18 = json.load(open(r18_path))["summary"]["per_fold"]
    r18 = np.array(r18)
    gap = (a - r18) * 100
    t, p = stats.ttest_1samp(gap, 0.0)
    rng = np.random.RandomState(20261211)
    boots = []
    for _ in range(10000):
        idx = rng.choice(len(a), size=len(a), replace=True)
        boots.append((a[idx] - r18[idx]).mean() * 100)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    out = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backbone": "convnext_tiny",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_folds": len(accs),
        "accs": [float(x) for x in accs],
        "mean": mean_acc,
        "std": sd,
        "paired_vs_grouped_resnet18": {
            "per_fold": [float(gap[i]) for i in range(len(gap))],
            "mean_gap_pp": float(gap.mean()),
            "t": float(t),
            "p": float(p),
            "bootstrap_ci95_pp": [float(lo), float(hi)],
            "bootstrap_note": "Fold-resampling bootstrap, B=10000, seed=20261211; descriptive because 5 folds share ~80% training data.",
        },
        "protocol": f"convnext_tiny ImageNet-1k, AdamW lr={LR} wd={WD}, cosine, bs={BATCH}, {EPOCHS}ep, best-val, one seed={SEED} per fold, grouped source-leaf",
        "elapsed_s": round(time.time() - t0, 2),
        "note": "Strongest CNN baseline (full-data 91.2%) under the same grouped folds as the grouped CLIP canonical run. Descriptive; not HPO-matched.",
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] ConvNeXt grouped canonical: {mean_acc*100:.2f} ± {sd*100:.2f}%")
    print(f"vs ResNet-18: {gap.mean():+.2f}pp, 95% CI [{lo:+.2f}, {hi:+.2f}], p={p:.4f}")
    print(f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
