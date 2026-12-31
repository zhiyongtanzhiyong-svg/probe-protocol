"""
Grouped source-leaf replication of the canonical full-data fine-tuned CLIP recipe.

Why this exists
---------------
REVIVAL_PLAN P0.1 asks for the fine-tuned CLIP headline to be re-run under the
source-leaf-grouped 5-fold design. A full 9-config x 3-seed stage-1 + 15-seed
stage-2 HPO sweep for both ViT-L/14 checkpoints is not feasible on the local
RTX 4070 Ti within a reasonable session (estimated 10^2 h). This script runs
the *minimum decision-rule replication*: the same canonical full-data recipe
used in `cv_finetune_clip.py` (vis_lr=5e-6, head_lr=1e-3, 30 epochs, batch 32,
best-validation selection, mixed precision, gradient checkpointing), one seed
per fold, on the identical source-leaf-grouped folds used by the grouped
frozen-probe and grouped ResNet-18 checks.

Decision rule
-------------
If fine-tuned CLIP still leads (or at least remains competitive with) the
grouped fine-tuned ResNet-18 (86.9% +/- 0.8), the headline "fine-tuned CLIP
leads fine-tuned ResNet-18" is directionally leakage-robust under the
canonical recipe. If it trails, the headline must be demoted to "image-level
split / canonical-recipe-only, pending grouped HPO replication".

Output: results/grouped_finetune_clip_canonical_20261205.json
Checkpoint: data/.ckpt_grouped_finetune_clip_canonical_20261205.json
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
import torchvision.transforms as T
import open_clip
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from cv_protocol import set_seed  # noqa: E402
from resnet_grouped5fold_20261205 import make_fold_split, CLASS_TO_IDX  # noqa: E402

CKPTS = {
    "dfn_clip": "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin",
    "laion2b": "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin",
}
MODEL = "ViT-L-14"
NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_FOLDS = 5
SEED = 0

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

EPOCHS = 30
BATCH = 32
VIS_LR = 5e-6
HEAD_LR = 1e-3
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
        label_idx = CLASS_TO_IDX[label]
        return {"image": img, "label": torch.tensor(label_idx, dtype=torch.long)}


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
    return model, head, preprocess


def forward(model, head, img):
    return head(model.visual(img))


@torch.no_grad()
def evaluate(model, head, loader):
    model.eval()
    correct = tot = 0
    for batch in loader:
        logits = forward(model, head, batch["image"].to(DEVICE, non_blocking=True))
        pred = logits.argmax(1)
        lab = batch["label"].to(DEVICE, non_blocking=True)
        correct += int((pred == lab).sum())
        tot += int(lab.numel())
    return correct / max(tot, 1)


def run_one(model, head, vis_params, pretrained_visual, train_dl, val_dl, test_dl,
            save_path=None):
    """One canonical-recipe fine-tune run; returns (best_val, best_test, best_ep).

    If save_path is given, the visual+head state at the best-val epoch is
    written there atomically (tmp + os.replace) on each val improvement.
    """
    set_seed(SEED)
    model.visual.load_state_dict(pretrained_visual, strict=False)
    nn.init.kaiming_uniform_(head.weight, a=5)
    torch.nn.init.zeros_(head.bias)

    opt = torch.optim.AdamW([
        {"params": vis_params, "lr": VIS_LR},
        {"params": [head.weight, head.bias], "lr": HEAD_LR, "weight_decay": 0.0},
    ], weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()

    best_val, best_test, best_ep = -1.0, -1.0, -1
    for ep in range(EPOCHS):
        model.train()
        for batch in train_dl:
            img = batch["image"].to(DEVICE, non_blocking=True)
            lab = batch["label"].to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = crit(forward(model, head, img), lab)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(vis_params + [head.weight, head.bias], 1.0)
            scaler.step(opt)
            scaler.update()
        sch.step()
        val_acc = evaluate(model, head, val_dl)
        if val_acc > best_val:
            best_val, best_ep = val_acc, ep + 1
            best_test = evaluate(model, head, test_dl)
            if save_path:
                blob = {"visual": {k: v.detach().cpu().clone()
                                   for k, v in model.visual.state_dict().items()},
                        "head": {k: v.detach().cpu().clone()
                                 for k, v in head.state_dict().items()},
                        "best_val": float(best_val), "best_ep": int(best_ep)}
                tmp = save_path + ".tmp"
                torch.save(blob, tmp)
                os.replace(tmp, save_path)
    return float(best_val), float(best_test), int(best_ep)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", type=str, default="both", help="dfn_clip|laion2b|both")
    ap.add_argument("--out", type=str,
                    default=os.path.join(REPO, "results/grouped_finetune_clip_canonical_20261205.json"))
    ap.add_argument("--ckpt", type=str,
                    default=os.path.join(REPO, "data/.ckpt_grouped_finetune_clip_canonical_20261205.json"))
    ap.add_argument("--canary", action="store_true", help="run only fold 0 for the first checkpoint")
    ap.add_argument("--save-weights-dir", type=str, default=None,
                    help="if set, save best-val visual+head weights per fold there")
    args = ap.parse_args()
    if args.save_weights_dir:
        os.makedirs(args.save_weights_dir, exist_ok=True)

    which = ["dfn_clip", "laion2b"] if args.which == "both" else [args.which]
    if args.canary:
        which = [which[0]]

    items, folds = make_fold_split()
    if args.canary:
        folds = folds[:1]
    print(f"Device: {DEVICE}", flush=True)
    print(f"Folds: {[(len(f['fit']), len(f['val']), len(f['test'])) for f in folds]}", flush=True)

    ckpt = _load_ckpt(args.ckpt) or {"completed": {}}
    results = {
        "date": time.strftime("%Y-%m-%d"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "purpose": (
            "Grouped source-leaf replication of the canonical full-data fine-tuned CLIP recipe "
            "(P0.1 minimum decision-rule run; full grouped HPO pending due to compute budget)."
        ),
        "grouping_key": "(label, IMG_NNNN); TV prefix excluded",
        "recipe": {
            "epochs": EPOCHS, "batch": BATCH, "vis_lr": VIS_LR, "head_lr": HEAD_LR,
            "weight_decay": WD, "seed": SEED,
            "selection": "best validation accuracy per epoch",
        },
        "arms": {},
    }

    # Load the grouped ResNet reference (same folds) for paired comparison.
    resnet_path = os.path.join(REPO, "results/resnet_grouped5fold_20261205.json")
    resnet_ref = None
    if os.path.exists(resnet_path):
        with open(resnet_path) as f:
            resnet_ref = json.load(f)

    for name in which:
        t0 = time.time()
        model, head, preprocess = build_model(os.path.join(REPO, CKPTS[name]))
        vis_params = [p for p in model.visual.parameters() if p.requires_grad]
        pretrained_visual = {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()}

        folds_out = []
        for fold, f in enumerate(folds):
            run_key = f"{name}:fold{fold}"
            if run_key in ckpt["completed"]:
                r = ckpt["completed"][run_key]
                print(f"[{name}] fold {fold}: cached val={r['best_val']*100:.2f}% "
                      f"test={r['best_test']*100:.2f}%", flush=True)
                folds_out.append(r)
                continue

            fit_items = [(os.path.join(REPO, "data", "tpdd", items[i][2], items[i][0]), items[i][1])
                         for i in f["fit"]]
            val_items = [(os.path.join(REPO, "data", "tpdd", items[i][2], items[i][0]), items[i][1])
                         for i in f["val"]]
            test_items = [(os.path.join(REPO, "data", "tpdd", items[i][2], items[i][0]), items[i][1])
                          for i in f["test"]]

            train_dl = DataLoader(SimpleDataset(fit_items, CLIP_TRAIN_TF), BATCH, shuffle=True,
                                  num_workers=4, pin_memory=True)
            val_dl = DataLoader(SimpleDataset(val_items, preprocess), BATCH, shuffle=False,
                                num_workers=4, pin_memory=True)
            test_dl = DataLoader(SimpleDataset(test_items, preprocess), BATCH, shuffle=False,
                                 num_workers=4, pin_memory=True)

            save_path = (os.path.join(args.save_weights_dir, f"{name}_fold{fold}.pth")
                         if args.save_weights_dir else None)
            best_val, best_test, best_ep = run_one(
                model, head, vis_params, pretrained_visual, train_dl, val_dl, test_dl,
                save_path=save_path)
            r = {
                "fold": fold,
                "n_fit": len(f["fit"]), "n_val": len(f["val"]), "n_test": len(f["test"]),
                "best_val": round(best_val, 4), "best_test": round(best_test, 4),
                "best_epoch": best_ep, "elapsed_s": round(time.time() - t0, 1),
            }
            ckpt["completed"][run_key] = r
            _save_ckpt(args.ckpt, ckpt)
            folds_out.append(r)
            print(f"[{name}] fold {fold}: val={best_val*100:.2f}% -> test={best_test*100:.2f}% "
                  f"({time.time()-t0:.0f}s)", flush=True)

        accs = [r["best_test"] for r in folds_out]
        arm = {
            "checkpoint": name,
            "n_folds": len(folds_out),
            "folds": folds_out,
            "mean_test": round(float(np.mean(accs)), 4),
            "sd_test": round(float(np.std(accs, ddof=1)), 4) if len(accs) > 1 else None,
            "accs": accs,
        }

        if resnet_ref and resnet_ref.get("summary", {}).get("per_fold"):
            rn = resnet_ref["summary"]["per_fold"][:len(accs)]
            a = np.array(accs)
            b = np.array(rn)
            d = a - b
            t, p = stats.ttest_1samp(d, 0)
            arm["paired_vs_grouped_resnet"] = {
                "resnet_accs": b.tolist(),
                "mean_gap_pp": round(float(d.mean()) * 100, 2),
                "t": round(float(t), 3), "df": int(len(a) - 1),
                "p_two_sided": round(float(p), 5),
                "fold_gaps_pp": [round(float(x) * 100, 2) for x in d],
                "note": ("Canonical-recipe grouped CLIP vs grouped HPO ResNet-18; same folds. "
                         "Directional decision-rule check, not a fully HPO-matched comparison."),
            }

        results["arms"][name] = arm

    if resnet_ref:
        results["grouped_resnet_reference"] = {
            "mean_test": resnet_ref["summary"]["mean_test"],
            "sd_test": resnet_ref["summary"]["sd_test"],
            "per_fold": resnet_ref["summary"]["per_fold"],
        }

    results["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== SUMMARY ===", flush=True)
    for name, arm in results["arms"].items():
        sd_txt = "n/a" if arm["sd_test"] is None else f"{arm['sd_test']*100:.2f}%"
        print(f"  {name}: {arm['mean_test']*100:.2f}% +/- {sd_txt} "
              f"over {arm['n_folds']} grouped folds", flush=True)
        pv = arm.get("paired_vs_grouped_resnet")
        if pv:
            print(f"    vs grouped ResNet {resnet_ref['summary']['mean_test']*100:.2f}%: "
                  f"gap {pv['mean_gap_pp']:+.2f}pp, t({pv['df']})={pv['t']}, "
                  f"p_two={pv['p_two_sided']}", flush=True)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
