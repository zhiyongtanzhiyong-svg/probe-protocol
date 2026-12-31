"""
Grouped source-leaf HPO for fine-tuned CLIP — DFN-CLIP + LAION-2B (REVIVAL_PLAN P0.1, heavy item).

Why this exists
---------------
The image-split K-shot/full-data CLIP-vs-ResNet comparisons use a 9-config matched search
(3 LR x 3 epochs, stage-1 selection on 3 seeds by VALIDATION only, stage-2 winner x 15
seeds). Under the source-leaf-grouped 5-fold design, the full-data arms so far ran only the
canonical single-config recipe (grouped_finetune_clip_canonical_20261205.py) — the grouped
ResNet-18 baseline, by contrast, HAS the full 9-config search
(resnet_grouped5fold_20261205.json). This script gives both CLIP checkpoints the same
9-config grouped HPO, closing the "both-sides searched under the grouped design" gap.

Protocol (mirrors resnet_grouped5fold_20261205.py exactly, with the CLIP arm):
  * folds: StratifiedGroupKFold(5, seed 42) over all 1571 TPDD images; group key (class, IMG-n)
  * grid: [5e-6, 2e-5, 5e-5] x [30, 100, 300] == 9 configs (equal-size fairness contract,
    same CLIP grid as the image-split K-shot HPO)
  * stage 1: 9 configs x 3 seeds {0,1,2}, selected per fold on mean best-VALIDATION only
  * stage 2: per-fold winner re-run from scratch, 15 seeds {0..14}
  * recipe: AdamW wd=0.01 (head wd 0, head lr 1e-3), CosineAnnealingLR per epoch, AMP,
    grad-clip 1.0, batch 32, best-val selection (val every epoch), test once at best-val
  * independent-seed guard: backbone restored to pretrained init + head re-init before every run
  * resumable: per-run checkpoints under the --ckpt JSON

Output: data/grouped_hpo_clip_20261213.json
Run: python3 scripts/grouped_hpo_clip_20261213.py --which both
     (one process per GPU; --which dfn_clip|laion2b to split across GPUs)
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

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from cv_protocol import set_seed                                # noqa: E402
from resnet_grouped5fold_20261205 import make_fold_split, CLASS_TO_IDX, DATA, N_FOLDS  # noqa: E402

CKPTS = {
    "dfn_clip": os.path.join(REPO, "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin"),
    "laion2b": os.path.join(REPO, "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin"),
}
MODEL = "ViT-L-14"
NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 32
LR_GRID = [5e-6, 2e-5, 5e-5]
EPOCH_GRID = [30, 100, 300]   # reinterpreted as a MAX budget (see EARLY-STOP AMENDMENT A3)
PATIENCE = 30                  # EARLY-STOP AMENDMENT A3: stop after 30 epochs w/o val improvement
STAGE1_SEEDS = [0, 1, 2]
STAGE2_SEEDS = list(range(15))
HEAD_LR = 1e-3
WD = 0.01

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TRAIN_TF = T.Compose([
    T.Resize(256),
    T.RandomResizedCrop(224, scale=(0.85, 1.0)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(15),
    T.ColorJitter(0.2, 0.2, 0.2, 0.05),
    T.ToTensor(),
    T.Normalize(CLIP_MEAN, CLIP_STD),
])
EVAL_TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])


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


def build_arm(ckpt_path):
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
    return model, head, pre, vis_params


@torch.no_grad()
def evaluate(model, head, loader):
    model.eval()
    correct = tot = 0
    for batch in loader:
        logits = head(model.visual(batch["image"].to(DEVICE, non_blocking=True)))
        pred = logits.argmax(1)
        lab = batch["label"].to(DEVICE, non_blocking=True)
        correct += int((pred == lab).sum())
        tot += int(lab.numel())
    return correct / max(tot, 1)


def run_one(model, head, pre, vis_params, lr, epochs, seed, train_dl, val_dl, test_dl):
    set_seed(seed)
    model.visual.load_state_dict(pre, strict=False)
    nn.init.kaiming_uniform_(head.weight, a=5)
    nn.init.zeros_(head.bias)

    opt = torch.optim.AdamW(
        [{"params": vis_params, "lr": lr},
         {"params": [head.weight, head.bias], "lr": HEAD_LR, "weight_decay": 0.0}],
        weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()

    best_val, best_test, best_ep = -1.0, -1.0, -1
    since_best = 0   # EARLY-STOP AMENDMENT A3: patience counter (epochs w/o val improvement)
    for ep in range(epochs):
        model.train(); head.train()
        for batch in train_dl:
            img = batch["image"].to(DEVICE, non_blocking=True)
            lab = batch["label"].to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = crit(head(model.visual(img)), lab)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(vis_params + [head.weight, head.bias], 1.0)
            scaler.step(opt)
            scaler.update()
        sch.step()
        val_acc = evaluate(model, head, val_dl)
        if val_acc > best_val:
            best_val, best_ep = val_acc, ep + 1
            best_test = evaluate(model, head, test_dl)   # test exactly once at best-val
            since_best = 0
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break   # EARLY-STOP AMENDMENT A3: plateaued; cap the max-epoch budget
    return float(best_val), float(best_test), int(best_ep)


def run_arm_name(arm_name, ck, ckpt_path, out_path, canary=False):
    """canary=True runs the REAL path restricted to fold 0, first config, seed 0
    (pre-run gate; cell key identical to the full run, so it is skipped on resume)."""
    model, head, pre, vis_params = build_arm(CKPTS[arm_name])
    items, folds = make_fold_split()
    print(f"===== {arm_name} {'(CANARY)' if canary else ''} =====", flush=True)
    results = {"arm": arm_name, "folds": []}
    first_cfg_done = False

    for fold, f in enumerate(folds):
        if canary and fold != 0:
            continue
        fit_items = [(os.path.join(DATA, "tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["fit"]]
        val_items = [(os.path.join(DATA, "tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["val"]]
        test_items = [(os.path.join(DATA, "tpdd", items[i][2], items[i][0]), items[i][1]) for i in f["test"]]
        train_dl = DataLoader(SimpleDataset(fit_items, TRAIN_TF), BATCH, shuffle=True, num_workers=0, pin_memory=True)
        val_dl = DataLoader(SimpleDataset(val_items, EVAL_TF), BATCH, shuffle=False, num_workers=0, pin_memory=True)
        test_dl = DataLoader(SimpleDataset(test_items, EVAL_TF), BATCH, shuffle=False, num_workers=0, pin_memory=True)

        pfx = f"{arm_name}"
        scores = {}
        for lr in LR_GRID:
            for ep in EPOCH_GRID:
                if canary and (lr, ep) != (LR_GRID[0], EPOCH_GRID[0]):
                    continue
                key = f"lr={lr},ep={ep}"
                val_accs = []
                for seed in STAGE1_SEEDS:
                    if canary and seed != STAGE1_SEEDS[0]:
                        continue
                    rk = f"{pfx}|fold{fold}|s1|{key}|seed{seed}"
                    if rk in ck["completed"]:
                        val_accs.append(ck["completed"][rk]["best_val"])
                        continue
                    t0 = time.time()
                    bv, bt, be = run_one(model, head, pre, vis_params, lr, ep, seed, train_dl, val_dl, test_dl)
                    ck["completed"][rk] = {"best_val": bv, "test": bt, "best_ep": be,
                                          "elapsed_s": round(time.time() - t0, 1)}
                    _save_ckpt(ckpt_path, ck)
                    val_accs.append(bv)
                    print(f"  {pfx} fold{fold} {key} seed{seed}: val={bv*100:.1f}% "
                          f"test={bt*100:.1f}% ep={be}", flush=True)
                scores[key] = float(np.mean(val_accs))
                first_cfg_done = True
        if canary:
            assert first_cfg_done, "canary must complete its single stage-1 cell"
            last = {k: v for k, v in ck["completed"].items() if k.startswith(pfx + "|fold0|s1")}
            for k, v in last.items():
                print(f"  CANARY OK {k}: val={v['best_val']*100:.2f}% test={v['test']*100:.2f}% ep={v['best_ep']} "
                      f"({v['elapsed_s']}s)", flush=True)
            return
        best_key = max(scores, key=scores.get)
        lr_b, ep_b = (float(x.split("=")[1]) for x in best_key.split(","))
        ep_b = int(ep_b)
        print(f"  {pfx} fold{fold}: stage-1 winner {best_key} (mean val {scores[best_key]*100:.1f}%)", flush=True)

        s2_tests = []
        for seed in STAGE2_SEEDS:
            rk = f"{pfx}|fold{fold}|s2|{best_key}|seed{seed}"
            if rk in ck["completed"]:
                s2_tests.append(ck["completed"][rk]["test"])
                continue
            t0 = time.time()
            bv, bt, be = run_one(model, head, pre, vis_params, lr_b, ep_b, seed, train_dl, val_dl, test_dl)
            ck["completed"][rk] = {"best_val": bv, "test": bt, "best_ep": be,
                                  "elapsed_s": round(time.time() - t0, 1)}
            _save_ckpt(ckpt_path, ck)
            s2_tests.append(bt)
            print(f"  {pfx} fold{fold} stage2 {best_key} seed{seed}: test={bt*100:.1f}% "
                  f"ep={be} ({time.time()-t0:.0f}s)", flush=True)

        results["folds"].append({"fold": fold, "best_config": best_key,
                                 "stage1_scores": {k: round(v, 4) for k, v in scores.items()},
                                 "stage2_mean_test": round(float(np.mean(s2_tests)), 4),
                                 "stage2_sd_test": round(float(np.std(s2_tests, ddof=1)), 4),
                                 "n_fit": len(f["fit"]), "n_val": len(f["val"]), "n_test": len(f["test"])})
        print(f"  {pfx} fold{fold} DONE: stage2 mean test = {np.mean(s2_tests)*100:.1f}% "
              f"+/- {np.std(s2_tests, ddof=1)*100:.1f}%", flush=True)

    accs = [fd["stage2_mean_test"] for fd in results["folds"]]
    results["summary"] = {"mean_test": round(float(np.mean(accs)), 4),
                          "sd_test": round(float(np.std(accs, ddof=1)), 4), "per_fold": accs}
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  {pfx} GROUPED HPO: mean test = {np.mean(accs)*100:.1f}% "
          f"+/- {np.std(accs, ddof=1)*100:.1f}%  saved {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="both", choices=["dfn_clip", "laion2b", "both"])
    ap.add_argument("--ckpt", default=os.path.join(REPO, "data/.ckpt_grouped_hpo_clip_20261213.json"))
    ap.add_argument("--out", default=os.path.join(REPO, "results/grouped_hpo_clip_20261213.json"))
    ap.add_argument("--canary", action="store_true",
                    help="dfn_clip fold0, first config (5e-6/30ep), seed 0 — exercises the real path")
    a = ap.parse_args()
    if a.canary:
        a.which = "dfn_clip"

    ck = _load_ckpt(a.ckpt) or {"completed": {}}
    if ck.get("completed"):
        print(f"Resuming: {len(ck['completed'])} cells done", flush=True)

    meta = {"date": time.strftime("%Y-%m-%d"),
            "purpose": "P0.1 full grouped HPO for both CLIP checkpoints (REVIVAL_PLAN P0.1)",
            "protocol": "9-config (3 LR x 3 epochs) stage-1 (3 seeds, val-only selection) + "
                        "stage-2 (winner x 15 seeds), per source-leaf-grouped fold; "
                        "mirrors scripts/resnet_grouped5fold_20261205.py with the CLIP arm",
            "grid": {"lr": LR_GRID, "epochs": EPOCH_GRID},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "open_clip": open_clip.__version__,
            "arms_done": []}
    for arm_name in (["dfn_clip", "laion2b"] if a.which == "both" else [a.which]):
        run_arm_name(arm_name, ck, a.ckpt, a.out, canary=a.canary)
        if not a.canary:
            meta["arms_done"].append(arm_name)
    if not a.canary:
        with open(os.path.join(REPO, "results", ".grouped_hpo_meta_20261213.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
