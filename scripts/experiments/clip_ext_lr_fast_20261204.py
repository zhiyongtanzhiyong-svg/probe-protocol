"""
Fast CLIP extended-LR test: targeted configs only.
K=5: lr=[1e-6, 3e-6] x ep=[30, 100]  (original winner at lr=2e-5, ep=100 - interior)
K=10: lr=[1e-4, 3e-4] x ep=[100, 300] (original winner at lr=5e-5, ep=300 - upper boundary)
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
import os, sys, json, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import open_clip

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from dataset import TPDDDataset, worker_init_fn
from coop_experiment import kshot_subset_idx
import torchvision.transforms as T

CKPTS = {
    "dfn_clip": "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin",
    "laion2b": "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin",
}
MODEL = "ViT-L-14"
NC = 16
DEVICE = "cuda"
SEED_OFFSET = 500
VAL_EVERY = 10
HEAD_LR = 1e-3
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_TRAIN_TF = T.Compose([
    T.Resize(256), T.RandomResizedCrop(224, scale=(0.85, 1.0)),
    T.RandomHorizontalFlip(p=0.5), T.RandomRotation(15),
    T.ColorJitter(0.2, 0.2, 0.2, 0.05), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD),
])

CONFIGS = {
    5: {"lr_grid": [1e-6, 3e-6], "ep_grid": [30, 100]},
    10: {"lr_grid": [1e-4, 3e-4], "ep_grid": [100, 300]},
}
EXISTING_WINNER = {5: 0.756, 10: 0.8212}


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)


class Sub(Dataset):
    def __init__(self, base, idx): self.base, self.idx = base, np.asarray(idx)
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): return self.base[int(self.idx[i])]


@torch.no_grad()
def evaluate(model, head, dl):
    model.eval(); correct = tot = 0
    for b in dl:
        logits = head(model.visual(b["image"].to(DEVICE)))
        correct += int((logits.argmax(1) == b["label"].to(DEVICE)).sum())
        tot += b["label"].numel()
    return correct / max(tot, 1)


def run_config(ckpt, K, lr, ep, seed, batch, train_full, val_dl, test_dl,
               model, head, vis_params, pretrained_visual, labels):
    set_seed(seed)
    model.visual.load_state_dict(pretrained_visual)
    torch.nn.init.kaiming_uniform_(head.weight, a=5)
    torch.nn.init.zeros_(head.bias)
    idx = kshot_subset_idx(labels, K, seed + SEED_OFFSET)
    sub = Sub(train_full, idx)
    train_dl = DataLoader(sub, batch_size=min(batch, len(sub)), shuffle=True,
                          num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn)
    opt = torch.optim.AdamW([
        {"params": vis_params, "lr": lr},
        {"params": [head.weight, head.bias], "lr": HEAD_LR, "weight_decay": 0.0},
    ], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    best_val, best_test = -1.0, -1.0
    t0 = time.time()
    for e in range(ep):
        model.train()
        for b in train_dl:
            img, lab = b["image"].to(DEVICE), b["label"].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = crit(head(model.visual(img)), lab)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(vis_params + [head.weight, head.bias], 1.0)
            scaler.step(opt); scaler.update()
        sch.step()
        if (e + 1) % VAL_EVERY == 0 or e == ep - 1:
            v = evaluate(model, head, val_dl)
            if v > best_val:
                best_val = v
                best_test = evaluate(model, head, test_dl)
    return {"seed": seed, "val": round(float(best_val), 4), "test": round(float(best_test), 4),
            "t": round(time.time() - t0, 1)}


def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    cfg = CONFIGS[K]
    out_path = os.path.join(REPO, f"data/clip_ext_lr_k{K}_20261204.json")
    t0 = time.time()
    results = {"K": K, "date": "2026-12-04", "n_seeds": n_seeds,
               "lr_grid": cfg["lr_grid"], "ep_grid": cfg["ep_grid"],
               "existing_winner_val": EXISTING_WINNER[K], "results": {}}

    for name, ckpt in CKPTS.items():
        print(f"\n=== {name} K={K} ===", flush=True)
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=ckpt)
        model = model.to(DEVICE)
        for p in model.parameters(): p.requires_grad = False
        for p in model.visual.parameters(): p.requires_grad = True
        if hasattr(model.visual, "set_grad_checkpointing"): model.visual.set_grad_checkpointing(True)
        head = nn.Linear(model.visual.output_dim, NC).to(DEVICE)
        vis_params = [p for p in model.visual.parameters() if p.requires_grad]
        pretrained_visual = {k: v.clone() for k, v in model.visual.state_dict().items()}

        train_full = TPDDDataset("train", transform=CLIP_TRAIN_TF)
        val_full = TPDDDataset("validation", transform=preprocess)
        test_full = TPDDDataset("test", transform=preprocess)
        val_dl = DataLoader(val_full, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        test_dl = DataLoader(test_full, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        labels = np.asarray(train_full.label_ids)

        all_configs = []
        for lr in cfg["lr_grid"]:
            for ep in cfg["ep_grid"]:
                runs = [run_config(ckpt, K, lr, ep, s, 32, train_full, val_dl, test_dl,
                                   model, head, vis_params, pretrained_visual, labels)
                        for s in range(n_seeds)]
                mv = float(np.mean([r["val"] for r in runs]))
                mt = float(np.mean([r["test"] for r in runs]))
                all_configs.append({"lr": lr, "ep": ep, "mean_val": round(mv, 4),
                                    "mean_test": round(mt, 4), "runs": runs})
                print(f"  lr={lr:.0e} ep={ep:<4d} val={mv*100:.2f}% test={mt*100:.2f}%", flush=True)

        best = max(all_configs, key=lambda c: c["mean_val"])
        existing = EXISTING_WINNER[K]
        results["results"][name] = {
            "configs": all_configs,
            "best_new": {"lr": best["lr"], "ep": best["ep"], "val": best["mean_val"]},
            "existing_winner_val": existing,
            "new_beats_existing": best["mean_val"] > existing,
        }
        if best["mean_val"] > existing:
            print(f"  ** NEW WINS: {best['mean_val']*100:.2f}% > {existing*100:.2f}%", flush=True)
        else:
            print(f"  Original stands (new best: {best['mean_val']*100:.2f}%)", flush=True)
        del model, head; torch.cuda.empty_cache()

    results["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(results, open(out_path, "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved {out_path} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
