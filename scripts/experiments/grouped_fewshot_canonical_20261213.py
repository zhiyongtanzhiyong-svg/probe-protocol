"""
Grouped source-leaf replication of the canonical K-shot fine-tune protocol (P0.1, REVIVAL_PLAN).

Why this exists
---------------
The few-shot headline ("fine-tuned CLIP leads fine-tuned ResNet-18 at K=1/2/5, and at
K=10 for DFN-CLIP") rests on the image-level train/val/test split. REVIVAL_PLAN P0.1 asks
for the few-shot replication under the source-leaf-grouped 5-fold design (leakage control).
The full 9-config grouped HPO is pending (heaviest item); this script runs the
*minimum decision-rule replication*: the canonical single-config recipes already used in
the image-split K-shot protocol, per grouped fold, 3 seeds per fold.

Arms (canonical recipes, identical to the image-split protocol):
  * dfn_clip   : ViT-L/14 DFN-CLIP, vis_lr=5e-6, head_lr=1e-3, 30 ep, wd=0.01
  * laion2b    : ViT-L/14 LAION-2B, same recipe
  * resnet18   : torchvision resnet18 IMAGENET1K_V1, lr=3e-4, 30 ep, wd=0.01
                (canonical per scripts/paired_kshot_a4.py:73)
All: AdamW, CosineAnnealingLR per epoch, AMP, grad-clip 1.0, batch 32, best-val-epoch
selection with test evaluated exactly once at best-val. Support draw per (fold, seed) =
kshot_subset_idx(fit_pool_labels, K, seed+500) — the same function and seed offset as the
published K-shot rows, applied to each fold's fit pool.

Decision rule (REVIVAL_PLAN P0.1)
---------------------------------
If fine-tuned CLIP still leads (or stays competitive with) grouped ResNet-18 at each K,
the few-shot headline is directionally leakage-robust under the canonical recipe. If it
trails, the few-shot lead must be demoted to "image-level split only, pending grouped
HPO replication".

Output: results/grouped_fewshot_canonical_20261213.json
Checkpoint: data/.ckpt_grouped_fewshot_canonical_20261213.json
Run: python3 scripts/grouped_fewshot_canonical_20261213.py --k 5 --which all --seeds 3
     (one process per (k, which) cell; cells are resumable and independent)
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
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as TVM
import open_clip

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from cv_protocol import set_seed                                # noqa: E402
from dataset import worker_init_fn                              # noqa: E402 (deterministic eval loaders)
from resnet_grouped5fold_20261205 import make_fold_split, CLASS_TO_IDX, DATA, N_FOLDS  # noqa: E402
from coop_experiment import kshot_subset_idx                    # noqa: E402

CKPTS = {
    "dfn_clip": os.path.join(REPO, "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin"),
    "laion2b": os.path.join(REPO, "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin"),
}
MODEL = "ViT-L-14"
NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_OFFSET = 500

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_TRAIN_TF = None   # set in main (needs torchvision import order to be trivially safe)
import torchvision.transforms as T                               # noqa: E402
CLIP_TRAIN_TF = T.Compose([
    T.Resize(256),
    T.RandomResizedCrop(224, scale=(0.85, 1.0)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(15),
    T.ColorJitter(0.2, 0.2, 0.2, 0.05),
    T.ToTensor(),
    T.Normalize(CLIP_MEAN, CLIP_STD),
])
from dataset import TRAIN_TRANSFORM, EVAL_TRANSFORM              # noqa: E402  (ImageNet)

EPOCHS = 30
BATCH = 32
CLIP_VIS_LR = 5e-6
CLIP_HEAD_LR = 1e-3
RN18_LR = 3e-4
WD = 0.01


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


def _save_ckpt(path, ckpt):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ckpt, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _load_ckpt(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@torch.no_grad()
def evaluate(fwd, loader):
    eval_mode()   # arm's eval mode (global, set per arm in main/run path)
    correct = tot = 0
    for batch in loader:
        pred = fwd(batch["image"].to(DEVICE, non_blocking=True)).argmax(1)
        lab = batch["label"].to(DEVICE, non_blocking=True)
        correct += int((pred == lab).sum())
        tot += int(lab.numel())
    return correct / max(tot, 1)


def make_clip_arm(ckpt_path):
    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=ckpt_path)
    model = model.to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.visual.parameters():
        p.requires_grad = True
    if hasattr(model.visual, "set_grad_checkpointing"):
        model.visual.set_grad_checkpointing(True)
    head = nn.Linear(model.visual.output_dim, NC).to(DEVICE)
    pre = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}
    vis_params = [p for p in model.visual.parameters() if p.requires_grad]
    train_tf, eval_tf = CLIP_TRAIN_TF, T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

    def fwd(img):
        return head(model.visual(img))

    def train_mode():
        model.train(); head.train()

    def eval_mode():
        model.eval(); head.eval()

    def restore():
        model.visual.load_state_dict(pre, strict=False)
        nn.init.kaiming_uniform_(head.weight, a=5)
        nn.init.zeros_(head.bias)

    def param_groups():
        return [{"params": vis_params, "lr": CLIP_VIS_LR},
                {"params": [head.weight, head.bias], "lr": CLIP_HEAD_LR, "weight_decay": 0.0}]

    def clip_params():
        return vis_params + [head.weight, head.bias]

    return fwd, train_mode, eval_mode, restore, param_groups, clip_params, train_tf, eval_tf


def make_resnet18_arm():
    m = TVM.resnet18(weights=TVM.ResNet18_Weights.IMAGENET1K_V1).to(DEVICE)
    m.fc = nn.Linear(m.fc.in_features, NC).to(DEVICE)
    pre = {k: v.detach().cpu().clone() for k, v in m.state_dict().items() if not k.startswith("fc.")}
    body = [p for n, p in m.named_parameters() if not n.startswith("fc.")]

    def fwd(img):
        return m(img)

    def train_mode():
        m.train()

    def eval_mode():
        m.eval()

    def restore():
        m.load_state_dict(pre, strict=False)
        nn.init.kaiming_uniform_(m.fc.weight, a=5)
        nn.init.zeros_(m.fc.bias)

    def param_groups():
        return [{"params": body, "lr": RN18_LR},
                {"params": [m.fc.weight, m.fc.bias], "lr": CLIP_HEAD_LR, "weight_decay": 0.0}]

    def clip_params():
        return body + [m.fc.weight, m.fc.bias]

    return fwd, train_mode, eval_mode, restore, param_groups, clip_params, TRAIN_TRANSFORM, EVAL_TRANSFORM


def run_cell(arm, K, seeds, ck, ckpt_path, only_fold=None, only_seeds=None):
    """Run all (fold, seed) cells for one (arm, K); resume-safe.

    only_fold / only_seeds restrict the cell set (canary = real code path, fold 0 seed 0);
    cell keys are identical either way, so a canary cell is skipped on the full run.
    """
    items, folds = make_fold_split()
    done = 0
    for fold, f in enumerate(folds):
        if only_fold is not None and fold != only_fold:
            continue
        fit_items = [(os.path.join(DATA, "tpdd", items[i][2], items[i][0]), items[i][1])
                     for i in f["fit"]]
        val_items = [(os.path.join(DATA, "tpdd", items[i][2], items[i][0]), items[i][1])
                     for i in f["val"]]
        test_items = [(os.path.join(DATA, "tpdd", items[i][2], items[i][0]), items[i][1])
                      for i in f["test"]]
        fit_labels = np.array([CLASS_TO_IDX[it[1]] for it in fit_items])

        # workerized EVAL loaders are training-stream-identical to num_workers=0:
        # shuffle=False, no RNG in SimpleDataset.__getitem__, deterministic EVAL_TRANSFORM
        # (verified 2026-12-24; the stochastic TRAIN loader
        # is deliberately left at num_workers=0 to preserve the archived per-seed aug stream)
        val_dl = DataLoader(SimpleDataset(val_items, eval_tf), BATCH, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        test_dl = DataLoader(SimpleDataset(test_items, eval_tf), BATCH, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

        for s in seeds:
            if only_seeds is not None and s not in only_seeds:
                continue
            rk = f"{arm}|K={K}|fold{fold}|seed{s}"
            if rk in ck["completed"]:
                done += 1
                continue
            set_seed(s)
            restore()
            idx = np.sort(kshot_subset_idx(fit_labels, K, s + SEED_OFFSET))
            sub = [fit_items[i] for i in idx]
            train_dl = DataLoader(SimpleDataset(sub, train_tf), min(BATCH, len(sub)),
                                  shuffle=True, num_workers=0, pin_memory=True)
            opt = torch.optim.AdamW(param_groups(), weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            crit = nn.CrossEntropyLoss()
            scaler = torch.cuda.amp.GradScaler()

            best_val, best_test, best_ep = -1.0, -1.0, -1
            t0 = time.time()
            for ep in range(EPOCHS):
                train_mode()
                for batch in train_dl:
                    img = batch["image"].to(DEVICE, non_blocking=True)
                    lab = batch["label"].to(DEVICE, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast():
                        loss = crit(fwd(img), lab)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(clip_params(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                sch.step()
                val_acc = evaluate(fwd, val_dl)
                if val_acc > best_val:
                    best_val, best_ep = val_acc, ep + 1
                    best_test = evaluate(fwd, test_dl)
            r = {"arm": arm, "K": K, "fold": fold, "seed": s, "n_support": int(len(idx)),
                 "best_val": round(float(best_val), 4), "test": round(float(best_test), 4),
                 "best_epoch": int(best_ep), "elapsed_s": round(time.time() - t0, 1)}
            ck["completed"][rk] = r
            _save_ckpt(ckpt_path, ck)
            done += 1
            print(f"  {arm} K={K} fold{fold} seed{s}: val={r['best_val']*100:.2f}% "
                  f"test={r['test']*100:.2f}% ep={r['best_epoch']} ({r['elapsed_s']}s)", flush=True)
    return done


def aggregate(ck, K, arm, seeds):
    rows = [r for r in ck["completed"].values() if r["K"] == K and r["arm"] == arm]
    rows = [r for r in rows if r["seed"] in seeds]
    if not rows:
        return None
    by_fold = {}
    for r in rows:
        by_fold.setdefault(r["fold"], []).append(r["test"])
    per_fold = {f: round(float(np.mean(v)), 4) for f, v in sorted(by_fold.items())}
    return {"arm": arm, "K": K, "n_runs": len(rows), "per_fold_mean": per_fold,
            "mean": round(float(np.mean([r["test"] for r in rows])), 4),
            "std": round(float(np.std([r["test"] for r in rows], ddof=1)), 4),
            "sem": round(float(np.std([r["test"] for r in rows], ddof=1) / np.sqrt(len(rows))), 4)}


def main():
    global fwd, train_mode, eval_mode, restore, param_groups, clip_params, train_tf, eval_tf

    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--which", default="all", choices=["dfn_clip", "laion2b", "resnet18", "all"])
    ap.add_argument("--seeds", type=int, default=3, help="seeds per fold (0..seeds-1)")
    ap.add_argument("--out", default=os.path.join(REPO, "results/grouped_fewshot_canonical_20261213.json"))
    ap.add_argument("--ckpt", default=os.path.join(REPO, "data/.ckpt_grouped_fewshot_canonical_20261213.json"))
    ap.add_argument("--canary", action="store_true",
                    help="arm dfn_clip, K as given, fold 0, seed 0 only — exercises the REAL run_cell path")
    a = ap.parse_args()

    arms = ["dfn_clip", "laion2b", "resnet18"] if a.which == "all" else [a.which]
    seeds = list(range(a.seeds))
    if a.canary:
        arms = ["dfn_clip"]
        seeds = [0]

    ck = _load_ckpt(a.ckpt) or {"completed": {}}
    t0 = time.time()
    for arm_name in arms:
        print(f"===== arm={arm_name} K={a.k} seeds={seeds} =====", flush=True)
        if arm_name in CKPTS:
            fwd, train_mode, eval_mode, restore, param_groups, clip_params, train_tf, eval_tf = make_clip_arm(CKPTS[arm_name])
        else:
            fwd, train_mode, eval_mode, restore, param_groups, clip_params, train_tf, eval_tf = make_resnet18_arm()
        if a.canary:
            run_cell(arm_name, a.k, seeds, ck, a.ckpt, only_fold=0, only_seeds=[0])
        else:
            run_cell(arm_name, a.k, seeds, ck, a.ckpt)

    # write aggregate snapshot (all completed cells visible so far, per arm/K present)
    arms_present = sorted({r["arm"] for r in ck["completed"].values()})
    ks_present = sorted({r["K"] for r in ck["completed"].values()})
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "purpose": "P0.1 minimum decision-rule replication: canonical K-shot recipe under "
                   "source-leaf-grouped 5-fold (REVIVAL_PLAN P0.1; prereg plans/protocols/P02_SAMEARCH_PREREGISTRATION.md "
                   "is for the P0.2 arms — this script is the P0.1 grouped few-shot)",
        "protocol": {
            "folds": "StratifiedGroupKFold(5, seed 42) over all 1571 TPDD images; group key (class, IMG-n); "
                     "per fold: fit=80% groups, val=20% groups (whole groups), test=held-out fold",
            "support_draw": "kshot_subset_idx(fit_pool_labels, K, seed+500) — same function/offset as "
                            "scripts/paired_kshot_a4.py, applied per fold",
            "recipes": {"dfn_clip": "ViT-L/14 DFN, vis_lr=5e-6, head_lr=1e-3, 30ep, wd=0.01",
                        "laion2b": "ViT-L/14 LAION-2B, same recipe",
                        "resnet18": "IN-1k resnet18, lr=3e-4, 30ep, wd=0.01 (paired_kshot_a4 canonical)"},
            "selection": "best-val epoch (val evaluated every epoch); test once at best-val",
            "seeds_per_fold": a.seeds,
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "open_clip": open_clip.__version__,
        "n_completed_cells": len(ck["completed"]),
        "aggregates": [a_ for k in ks_present for a_ in
                       [aggregate(ck, k, a_, list(range(a.seeds)))
                        for a_ in arms_present] if a_ is not None],
        "elapsed_s_total": round(time.time() - t0, 1),
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {a.out} ({len(ck['completed'])} completed cells)", flush=True)
    for a_ in out["aggregates"]:
        print(f"  {a_['arm']:9s} K={a_['K']:<2d} mean={a_['mean']*100:.2f}% +/- {a_['std']*100:.2f} "
              f"(n={a_['n_runs']})  per-fold={[v*100 for v in a_['per_fold_mean'].values()][:2]}...", flush=True)


if __name__ == "__main__":
    main()
