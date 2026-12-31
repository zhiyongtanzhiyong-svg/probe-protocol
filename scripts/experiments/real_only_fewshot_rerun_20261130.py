"""Real-only few-shot robustness rerun (A2, 2026-11-30).

This script re-runs the already-selected few-shot fine-tuning cells on a
real-only support pool. It does not perform a new hyper-parameter search; it
uses the validation-selected configuration from the canonical fine-tuning runs
and changes only the support pool from all train files to real train files
(non `_aug*`, non `_paste*`, non `__on__` filenames).

Arms:
  clip_dfn   DFN-CLIP fine-tuned visual encoder + linear head
  clip_laion LAION-2B fine-tuned visual encoder + linear head
  resnet     ResNet-18 fine-tuned baseline

Outputs: data/real_only_{arm}_k{K}_20261130.json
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
import re
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from dataset import TPDDDataset, TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn  # noqa: E402
from model_zoo import ResNetBaseline, set_seed  # noqa: E402

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import open_clip  # noqa: E402

NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_OFFSET = 500
VAL_EVERY = 10
SYN = re.compile(r"(_aug\d+|_paste\d+|__on__)", re.I)

CKPTS = {
    "clip_dfn": "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin",
    "clip_laion": "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin",
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_TRAIN_TF = T.Compose([
    T.Resize(256),
    T.RandomResizedCrop(224, scale=(0.85, 1.0)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(15),
    T.ColorJitter(0.2, 0.2, 0.2, 0.05),
    T.ToTensor(),
    T.Normalize(CLIP_MEAN, CLIP_STD),
])

CLIP_CONFIG_FILES = {
    "clip_dfn": {
        1: "p3b_clip_finetune_kshot_k1_dfn.json",
        2: "p3b_clip_finetune_kshot_k2_dfn.json",
        5: "p3c_clip_finetune_kshot_dfn.json",
        10: "p3c_clip_finetune_kshot_dfn_k10.json",
    },
    "clip_laion": {
        1: "p3b_clip_finetune_kshot_k1_laion.json",
        2: "p3b_clip_finetune_kshot_k2_laion.json",
        5: "p3b_clip_finetune_kshot.json",
        10: "p3b_clip_finetune_kshot_k10.json",
    },
}

RESNET_CONFIG_FILES = {
    1: "p3b_resnet_kshot_matched_k1.json",
    2: "p3b_resnet_kshot_matched_k2.json",
    5: "resnet_kshot_lr_extend_5_20261104.json",
    10: "resnet_kshot_lr_extend_10_20261104.json",
}


class IndexSubset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[int(self.indices[i])]


def real_mask_for(train_ds):
    return np.array([not SYN.search(str(p)) for p in train_ds.images])


def real_only_kshot_idx(real_idx, labels, K, seed):
    rng = np.random.RandomState(seed + SEED_OFFSET)
    by_class = {i: [] for i in range(NC)}
    for idx in real_idx:
        by_class[int(labels[idx])].append(int(idx))
    sel = []
    per_class = {}
    for c in range(NC):
        idxs = np.asarray(by_class[c], dtype=int)
        n_take = min(K, len(idxs))
        if n_take == 0:
            per_class[c] = 0
            continue
        chosen = rng.choice(idxs, size=n_take, replace=False)
        sel.extend(int(x) for x in chosen)
        per_class[c] = int(n_take)
    return np.sort(np.asarray(sel, dtype=int)), per_class


def selected_clip_config(arm, K):
    fn = CLIP_CONFIG_FILES[arm][K]
    d = json.load(open(os.path.join(REPO, "data", fn)))
    sel = d["selected"]
    return {
        "vis_lr": float(sel["vis_lr"]),
        "epochs": int(sel["epochs"]),
        "source_file": f"data/{fn}",
        "source_mean_best_val": sel.get("mean_best_val"),
    }


def selected_resnet_config(K):
    fn = RESNET_CONFIG_FILES[K]
    d = json.load(open(os.path.join(REPO, "data", fn)))
    if K in (5, 10):
        sel = d["union_winner"]
    else:
        sel = d["selected"]
    return {
        "lr": float(sel["lr"]),
        "epochs": int(sel["epochs"]),
        "source_file": f"data/{fn}",
        "source_mean_best_val": sel.get("mean_best_val"),
    }


@torch.no_grad()
def evaluate(model, head, loader, use_head):
    model.eval()
    correct = tot = 0
    for batch in loader:
        img = batch["image"].to(DEVICE, non_blocking=True)
        lab = batch["label"].to(DEVICE, non_blocking=True)
        logits = head(model.visual(img)) if use_head else model(img)
        pred = logits.argmax(1)
        correct += int((pred == lab).sum())
        tot += int(lab.numel())
    return correct / max(tot, 1)


def build_clip(arm):
    ckpt = CKPTS[arm]
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"missing checkpoint: {ckpt}")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained=ckpt)
    model = model.to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.visual.parameters():
        p.requires_grad = True
    if hasattr(model.visual, "set_grad_checkpointing"):
        model.visual.set_grad_checkpointing(True)
    head = nn.Linear(model.visual.output_dim, NC).to(DEVICE)
    return model, head, preprocess


def run_clip(arm, K, cfg, train_full, model, head, val_dl, test_dl, seeds, batch):
    pretrained_visual = {k: v.detach().cpu().clone()
                         for k, v in model.visual.state_dict().items()}
    labels = np.asarray(train_full.label_ids)
    real_idx = np.where(real_mask_for(train_full))[0]
    vis_params = [p for p in model.visual.parameters() if p.requires_grad]
    crit = nn.CrossEntropyLoss()

    runs = []
    for seed in range(seeds):
        set_seed(seed)
        model.visual.load_state_dict(pretrained_visual)
        nn.init.kaiming_uniform_(head.weight, a=5)
        nn.init.zeros_(head.bias)

        idx, per_class = real_only_kshot_idx(real_idx, labels, K, seed)
        sub = IndexSubset(train_full, idx)
        train_dl = DataLoader(sub, batch_size=min(batch, len(sub)), shuffle=True,
                              num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn)
        opt = torch.optim.AdamW([
            {"params": vis_params, "lr": cfg["vis_lr"]},
            {"params": [head.weight, head.bias], "lr": 1e-3, "weight_decay": 0.0},
        ], weight_decay=0.01)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        scaler = torch.cuda.amp.GradScaler()
        best_val, best_test, best_ep = -1.0, -1.0, -1
        t0 = time.time()
        for ep in range(cfg["epochs"]):
            model.train()
            for batch_ in train_dl:
                img = batch_["image"].to(DEVICE, non_blocking=True)
                lab = batch_["label"].to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast():
                    loss = crit(head(model.visual(img)), lab)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(vis_params + [head.weight, head.bias], 1.0)
                scaler.step(opt)
                scaler.update()
            sch.step()
            if (ep + 1) % VAL_EVERY == 0 or ep == cfg["epochs"] - 1:
                val_acc = evaluate(model, head, val_dl, True)
                if val_acc > best_val:
                    best_val, best_ep = val_acc, ep + 1
                    best_test = evaluate(model, head, test_dl, True)
        runs.append({
            "seed": seed,
            "n_support": int(len(idx)),
            "per_class_support": {str(k): int(v) for k, v in per_class.items()},
            "best_val": round(float(best_val), 4),
            "test": round(float(best_test), 4),
            "best_epoch": int(best_ep),
            "elapsed_s": round(time.time() - t0, 1),
        })
        print(f"  {arm} K={K} seed {seed:2d}: val={best_val*100:.2f}% test={best_test*100:.2f}% "
              f"support={len(idx)} ({runs[-1]['elapsed_s']}s)", flush=True)
    return runs


def run_resnet(K, cfg, train_full, val_dl, test_dl, seeds, batch):
    labels = np.asarray(train_full.label_ids)
    real_idx = np.where(real_mask_for(train_full))[0]
    runs = []
    for seed in range(seeds):
        set_seed(seed)
        idx, per_class = real_only_kshot_idx(real_idx, labels, K, seed)
        sub = IndexSubset(train_full, idx)
        train_dl = DataLoader(sub, batch_size=min(batch, len(sub)), shuffle=True,
                              num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn)
        model = ResNetBaseline(NC).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        crit = nn.CrossEntropyLoss()
        best_val, best_test, best_ep = -1.0, -1.0, -1
        t0 = time.time()
        for ep in range(cfg["epochs"]):
            model.train()
            for batch_ in train_dl:
                img = batch_["image"].to(DEVICE, non_blocking=True)
                lab = batch_["label"].to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(img), lab)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sch.step()
            if (ep + 1) % VAL_EVERY == 0 or ep == cfg["epochs"] - 1:
                val_acc = evaluate(model, None, val_dl, False)
                if val_acc > best_val:
                    best_val, best_ep = val_acc, ep + 1
                    best_test = evaluate(model, None, test_dl, False)
        runs.append({
            "seed": seed,
            "n_support": int(len(idx)),
            "per_class_support": {str(k): int(v) for k, v in per_class.items()},
            "best_val": round(float(best_val), 4),
            "test": round(float(best_test), 4),
            "best_epoch": int(best_ep),
            "elapsed_s": round(time.time() - t0, 1),
        })
        print(f"  resnet K={K} seed {seed:2d}: val={best_val*100:.2f}% test={best_test*100:.2f}% "
              f"support={len(idx)} ({runs[-1]['elapsed_s']}s)", flush=True)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["clip_dfn", "clip_laion", "resnet"])
    ap.add_argument("--k", type=int, required=True, choices=[1, 2, 5, 10])
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    arm, K = args.arm, args.k
    t_main0 = time.time()
    if arm.startswith("clip"):
        cfg = selected_clip_config(arm, K)
        train_full = TPDDDataset("train", transform=CLIP_TRAIN_TF)
        model, head, preprocess = build_clip(arm)
        val_dl = DataLoader(TPDDDataset("validation", transform=preprocess), batch_size=64, shuffle=False,
                            num_workers=0, pin_memory=True)
        test_dl = DataLoader(TPDDDataset("test", transform=preprocess), batch_size=64, shuffle=False,
                             num_workers=0, pin_memory=True)
        runs = run_clip(arm, K, cfg, train_full, model, head, val_dl, test_dl, args.seeds, args.batch)
    else:
        cfg = selected_resnet_config(K)
        train_full = TPDDDataset("train", transform=TRAIN_TRANSFORM)
        val_dl = DataLoader(TPDDDataset("validation", transform=EVAL_TRANSFORM), batch_size=64, shuffle=False,
                            num_workers=0, pin_memory=True)
        test_dl = DataLoader(TPDDDataset("test", transform=EVAL_TRANSFORM), batch_size=64, shuffle=False,
                             num_workers=0, pin_memory=True)
        runs = run_resnet(K, cfg, train_full, val_dl, test_dl, args.seeds, args.batch)

    accs = [r["test"] for r in runs]
    out_path = args.out or os.path.join(REPO, f"data/real_only_{arm}_k{K}_20261130.json")
    res = {
        "date": time.strftime("%Y-%m-%d"),
        "purpose": "A2 real-only few-shot robustness rerun; uses already-selected fine-tuning config; no new search",
        "arm": arm,
        "K": K,
        "n_seeds": args.seeds,
        "seed_offset": SEED_OFFSET,
        "real_only_mask": "filename not matching (_aug\\d+|_paste\\d+|__on__)",
        "selected_config": cfg,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "per_seed": runs,
        "accs": [float(a) for a in accs],
        "mean": round(float(np.mean(accs)), 6),
        "std": round(float(np.std(accs, ddof=1)), 6) if len(accs) > 1 else 0.0,
        "sem": round(float(np.std(accs, ddof=1) / np.sqrt(len(accs))), 6) if len(accs) > 1 else 0.0,
        "elapsed_s": round(time.time() - t_main0, 1),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=2, ensure_ascii=False)
    print(f"\n=== {arm} K={K} real-only ===")
    print(f"  mean = {res['mean']*100:.2f}% +/- {res['std']*100:.2f}% (n={len(accs)})")
    print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
