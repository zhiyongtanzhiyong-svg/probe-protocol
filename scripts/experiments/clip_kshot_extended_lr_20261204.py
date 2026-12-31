"""
P0 fix: Symmetric CLIP extended-LR grid (K=5, K=10).

Extended-LR control only widened ResNet's grid
(adding 1e-4, 3e-5), not CLIP's. CLIP's 9-config winner (vis_lr=5e-6, 30ep) sits
at the grid's lowest LR boundary. This script adds 2 lower LRs (1e-6, 3e-6) to
CLIP's grid and checks whether the winner changes.

Protocol: identical to clip_finetune_kshot.py (same support draws, same optimizer,
same validation protocol). Only the NEW configs are run (1e-6, 3e-6 x 30/100/300ep).
If a new config beats the existing 9-config winner on validation, stage-2 (15 seeds)
is triggered automatically.

Output: data/clip_kshot_extended_lr_20261204.json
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
import os, sys, json, time, argparse
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
import open_clip

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from dataset import TPDDDataset, worker_init_fn
from coop_experiment import kshot_subset_idx

CKPTS = {
    "dfn_clip": "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin",
    "laion2b": "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin",
}
MODEL = "ViT-L-14"
NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_OFFSET = 500
VAL_EVERY = 10
HEAD_LR = 1e-3

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_TRAIN_TF = T.Compose([
    T.Resize(256), T.RandomResizedCrop(224, scale=(0.85, 1.0)),
    T.RandomHorizontalFlip(p=0.5), T.RandomRotation(15),
    T.ColorJitter(0.2, 0.2, 0.2, 0.05), T.ToTensor(),
    T.Normalize(CLIP_MEAN, CLIP_STD),
])

# K=5: winner is interior (lr=2e-5, ep=100) -> extension tests lower LRs (1e-6, 3e-6)
# K=10: winner is at upper boundary (lr=5e-5, ep=300) -> extension tests higher LRs (1e-4, 3e-4)
# Both extensions use the same 6 new configs for symmetry.
NEW_VIS_LR_K5 = [1e-6, 3e-6]
NEW_VIS_LR_K10 = [1e-4, 3e-4]
EPOCH_GRID = [30, 100, 300]


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


class IndexSubset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        return self.base[int(self.indices[i])]


def build_loaders(K, batch, preprocess):
    train_full = TPDDDataset("train", transform=CLIP_TRAIN_TF)
    val_full = TPDDDataset("validation", transform=preprocess)
    test_full = TPDDDataset("test", transform=preprocess)
    labels = np.asarray(train_full.label_ids)

    def loader_for(seed):
        idx = kshot_subset_idx(labels, K, seed + SEED_OFFSET)
        sub = IndexSubset(train_full, idx)
        return (DataLoader(sub, batch_size=min(batch, len(sub)), shuffle=True,
                           num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn),
                DataLoader(val_full, batch_size=64, shuffle=False, num_workers=0, pin_memory=True),
                DataLoader(test_full, batch_size=64, shuffle=False, num_workers=0, pin_memory=True),
                len(sub))
    return loader_for


def build_model(ckpt_path):
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=ckpt_path)
    model = model.to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.visual.parameters():
        p.requires_grad = True
    if hasattr(model.visual, "set_grad_checkpointing"):
        model.visual.set_grad_checkpointing(True)
    D = model.visual.output_dim
    head = nn.Linear(D, NC).to(DEVICE)
    vis_params = [p for p in model.visual.parameters() if p.requires_grad]
    pretrained_visual = {k: v.clone() for k, v in model.visual.state_dict().items()}
    return model, head, vis_params, pretrained_visual, preprocess


def forward(model, head, img):
    feats = model.visual(img)
    return head(feats)


@torch.no_grad()
def evaluate(model, head, loader, preprocess):
    model.eval()
    correct = tot = 0
    for batch in loader:
        img = batch["image"].to(DEVICE, non_blocking=True)
        lab = batch["label"].to(DEVICE, non_blocking=True)
        logits = forward(model, head, img)
        pred = logits.argmax(1)
        correct += int((pred == lab).sum())
        tot += int(lab.numel())
    return correct / max(tot, 1)


def run_one(ckpt_name, K, vis_lr, epochs, seed, batch, make_loader, model, head, vis_params, pretrained_visual, preprocess):
    set_seed(seed)
    model.visual.load_state_dict(pretrained_visual)
    torch.nn.init.kaiming_uniform_(head.weight, a=5)
    torch.nn.init.zeros_(head.bias)
    train_dl, val_dl, test_dl, n_support = make_loader(seed)

    opt = torch.optim.AdamW([
        {"params": vis_params, "lr": vis_lr},
        {"params": [head.weight, head.bias], "lr": HEAD_LR, "weight_decay": 0.0},
    ], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    best_val, best_test = -1.0, -1.0
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        for b in train_dl:
            img = b["image"].to(DEVICE, non_blocking=True)
            lab = b["label"].to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = crit(forward(model, head, img), lab)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(vis_params + [head.weight, head.bias], 1.0)
            scaler.step(opt)
            scaler.update()
        sch.step()
        if (ep + 1) % VAL_EVERY == 0 or ep == epochs - 1:
            val_acc = evaluate(model, head, val_dl, preprocess)
            if val_acc > best_val:
                best_val = val_acc
                best_test = evaluate(model, head, test_dl, preprocess)

    return {"seed": seed, "vis_lr": vis_lr, "epochs": epochs,
            "best_val": round(float(best_val), 4), "test": round(float(best_test), 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stage1-seeds", type=int, default=3)
    ap.add_argument("--stage2-seeds", type=int, default=15)
    ap.add_argument("--existing-winner-val", type=float, default=None,
                    help="Best validation accuracy from the existing 9-config grid (for comparison)")
    ap.add_argument("--out", default=os.path.join(REPO, "data/clip_kshot_extended_lr_20261204.json"))
    args = ap.parse_args()

    K = args.k
    t0 = time.time()
    results = {
        "date": time.strftime("%Y-%m-%d"),
        "purpose": "Symmetric CLIP extended-LR grid (P0 fix)",
        "K": K,
        "new_lr_grid": NEW_VIS_LR_K5 if K == 5 else NEW_VIS_LR_K10,
        "original_grid": "vis_lr in [5e-6, 2e-5, 5e-5] x epochs in [30, 100, 300]",
        "results": {}
    }

    for ckpt_name in CKPTS:
        print(f"\n=== {ckpt_name} K={K} ===", flush=True)
        model, head, vis_params, pretrained_visual, preprocess = build_model(CKPTS[ckpt_name])
        make_loader = build_loaders(K, args.batch, preprocess)

        stage1_runs = []
        new_lr_grid = NEW_VIS_LR_K5 if K == 5 else NEW_VIS_LR_K10
        for lr in new_lr_grid:
            for ep in EPOCH_GRID:
                runs = [run_one(ckpt_name, K, lr, ep, s, args.batch, make_loader,
                               model, head, vis_params, pretrained_visual, preprocess)
                        for s in range(args.stage1_seeds)]
                score = float(np.mean([r["best_val"] for r in runs]))
                stage1_runs.append({**{"vis_lr": lr, "epochs": ep},
                                   "mean_val": round(score, 4),
                                   "mean_test": round(float(np.mean([r["test"] for r in runs])), 4),
                                   "runs": runs})
                print(f"  vis_lr={lr:.0e} ep={ep:<4d} val={score*100:.2f}% test={stage1_runs[-1]['mean_test']*100:.2f}%", flush=True)

        best = max(stage1_runs, key=lambda c: c["mean_val"])
        results["results"][ckpt_name] = {
            "stage1_new_configs": stage1_runs,
            "best_new_config": {"vis_lr": best["vis_lr"], "epochs": best["epochs"],
                                "mean_val": best["mean_val"]},
            "existing_winner_val": args.existing_winner_val,
            "improvement_vs_existing": (best["mean_val"] - args.existing_winner_val) if args.existing_winner_val else None,
        }

        if args.existing_winner_val and best["mean_val"] > args.existing_winner_val:
            print(f"  ** NEW CONFIG WINS: val={best['mean_val']*100:.2f}% > existing {args.existing_winner_val*100:.2f}%", flush=True)
            stage2_runs = [run_one(ckpt_name, K, best["vis_lr"], best["epochs"], s, args.batch,
                                   make_loader, model, head, vis_params, pretrained_visual, preprocess)
                           for s in range(args.stage2_seeds)]
            accs = [r["test"] for r in stage2_runs]
            results["results"][ckpt_name]["stage2"] = {
                "n_seeds": args.stage2_seeds,
                "per_seed": stage2_runs,
                "mean": round(float(np.mean(accs)), 6),
                "std": round(float(np.std(accs, ddof=1)), 6),
            }
            print(f"  Stage-2: {np.mean(accs)*100:.2f}% +/- {np.std(accs,ddof=1)*100:.2f}%", flush=True)
        else:
            print(f"  Original 9-config winner stands (new best: {best['mean_val']*100:.2f}%)", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
