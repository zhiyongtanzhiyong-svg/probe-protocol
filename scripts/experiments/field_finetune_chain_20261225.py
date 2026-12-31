"""Field fine-tuned validation chain — completion of the S4 probe chain at the
FINE-TUNED level (completes the "validation chain": form a selection rule on
development data, fix model + label mapping, test the rule-selected model against
alternatives on an independent source).

Why this exists
---------------
S4 (field_probe_chain_20261224.py) ran the chain at the PROBE level: validation-
selected-C logistic probes on FROZEN TPDD features, 6 pre-specified field classes
(139/246 images), paired exact McNemar. It found the TPDD development signal does
NOT select a transferable arm. Its header records the restriction: "probe arms only
(full-data fine-tuned checkpoints are not archived and this machine is CPU-only)".

This script closes that gap on a GPU host: it FINE-TUNES the three arms on TPDD
development data, SAVES the best-validation checkpoints (the piece S4 could not do),
then evaluates them on the SAME 139 field images under the SAME pre-specified 6-class
mapping, with the SAME paired exact McNemar. The probe-vs-fine-tune contrast then
isolates whether fine-tuning changes the transfer conclusion.

Design (mirrors S4 exactly on everything except probe-vs-fine-tune)
-------------------------------------------------------------------
  * Arms: dfn_clip, laion2b (ViT-L/14, visual+linear head, differential LR),
    resnet18 (ImageNet-pretrained, matched budget). Canonical recipes:
      - CLIP:  vis_lr=5e-6, head_lr=1e-3, AdamW wd=0.01, cosine, batch 32, 30 ep,
               best-val selection, AMP + grad checkpointing, CLIP-native transforms
               (clip_finetune.py).
      - ResNet-18: AdamW lr=3e-4, cosine, batch 32, 30 ep, best-val, ImageNet
               transforms (canonical_fig_artifacts resnet protocol).
  * Training data: FULL TPDD train (1295, 16 classes); best-val selected on the
    TPDD validation split (138). (16-class, not 6-class: the 6-class TPDD validation
    slice has only 1 image each for anthracnose/black_shank, too small for reliable
    best-val selection; the field evaluation is 6-class regardless.)
  * 3 seeds per arm; the best-TPDD-validation seed per arm is the "rule-selected"
    checkpoint used for the paired McNemar (selection is dev-side, no field leakage);
    the 3-seed mean field accuracy is reported as robustness.
  * Field evaluation: 139 images, 6 pre-specified labels (FIELD_MAP identical to S4).
    Primary metric = 6-class-RESTRICTED argmax (logits masked to the mapped TPDD
    indices), directly comparable to S4's 6-class probe; secondary = full 16-class
    argmax. Paired exact McNemar between arms on the restricted predictions.
  * Field images carry NO source-leaf grouping; results are hypothesis-generating,
    not a transfer claim (same caveat as S4).

Outputs:
  checkpoints/field_finetune/{arm}_seed{seed}.pth   (fine-tuned weights)
  results/field_finetune_chain_20261225.json         (metrics + McNemar + rule test)

Run (GPU host):
  python3 scripts/experiments/field_finetune_chain_20261225.py            # train + eval
  python3 scripts/experiments/field_finetune_chain_20261225.py --eval-only # reuse ckpts
Resumable: a (arm, seed) whose .pth already exists is skipped on re-run.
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
import math
import time
import argparse
import collections

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.models as TVM
import open_clip
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "scripts", "common"))

from dataset import TPDDDataset, TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NC = 16
EPOCHS = 30
BATCH = 32
SEEDS = [0, 1, 2]
ARMS = ["dfn_clip", "laion2b", "resnet18"]

CKPTS = {
    "dfn_clip": os.path.join(REPO, "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin"),
    "laion2b": os.path.join(REPO, "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin"),
}
FT_DIR = os.environ.get("FIELD_FT_DIR", os.path.join(REPO, "checkpoints", "field_finetune"))
OUT = os.environ.get("FIELD_FT_OUT", os.path.join(REPO, "results", "field_finetune_chain_20261225.json"))

# --- S4-identical pre-specified mapping (field label -> TPDD class index) ---
FIELD_MAP = {"healthy": 6, "烟草花叶病": 12, "烟叶黑胫病": 1,
             "烟草炭疽病": 0, "烟草野火病": 15, "烟草蛙眼病": 4}
IDX = [0, 1, 4, 6, 12, 15]
NAMES = {0: "anthracnose", 1: "black_shank", 4: "frog_eye",
         6: "healthy", 12: "tmv", 15: "wildfire"}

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


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Arm builders
# --------------------------------------------------------------------------
def build_clip(ckpt_path, grad_ckpt=True):
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained=ckpt_path)
    model = model.to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.visual.parameters():
        p.requires_grad = True
    if grad_ckpt and hasattr(model.visual, "set_grad_checkpointing"):
        model.visual.set_grad_checkpointing(True)
    head = nn.Linear(model.visual.output_dim, NC).to(DEVICE)
    return model, head, preprocess


def build_resnet():
    m = TVM.resnet18(weights=TVM.ResNet18_Weights.IMAGENET1K_V1).to(DEVICE)
    m.fc = nn.Linear(m.fc.in_features, NC).to(DEVICE)
    return m


def arm_preprocess_eval(arm, clip_preprocess=None):
    """Eval transform matching each arm's training preprocessing."""
    return clip_preprocess if arm in ("dfn_clip", "laion2b") else EVAL_TRANSFORM


def arm_train_transform(arm, clip_preprocess=None):
    return CLIP_TRAIN_TF if arm in ("dfn_clip", "laion2b") else TRAIN_TRANSFORM


# --------------------------------------------------------------------------
# Fine-tuning (resumable; saves best-val checkpoint)
# --------------------------------------------------------------------------
def ft_path(arm, seed):
    return os.path.join(FT_DIR, f"{arm}_seed{seed}.pth")


def fine_tune(arm, seed):
    """Fine-tune one (arm, seed) on full TPDD train; save best-val checkpoint.

    Returns dict with tpdd_val/tpdd_test at best-val. Skips if .pth exists.
    """
    path = ft_path(arm, seed)
    if os.path.exists(path):
        try:
            blob = torch.load(path, map_location="cpu")
            _ = blob["state"]  # verify the file is loadable, not a half-written remnant
            print(f"  [{arm} seed{seed}] cached (tpdd_val={blob['tpdd_val']:.4f})", flush=True)
            return {"tpdd_val": blob["tpdd_val"], "tpdd_test": blob.get("tpdd_test", -1.0)}
        except Exception as e:  # corrupt/partial checkpoint from an interrupted save
            print(f"  [{arm} seed{seed}] unreadable checkpoint ({e}); re-training", flush=True)
            os.remove(path)

    os.makedirs(FT_DIR, exist_ok=True)
    print(f"  [{arm} seed{seed}] starting {EPOCHS}ep fine-tune ...", flush=True)
    set_seed(seed)
    is_clip = arm in ("dfn_clip", "laion2b")
    if is_clip:
        model, head, clip_pre = build_clip(CKPTS[arm])
        pretrained_visual = {k: v.detach().cpu().clone()
                             for k, v in model.visual.state_dict().items()}
        model.visual.load_state_dict(pretrained_visual)
        nn.init.kaiming_uniform_(head.weight, a=5); nn.init.zeros_(head.bias)
        vis_params = [p for p in model.visual.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            [{"params": vis_params, "lr": 5e-6},
             {"params": [head.weight, head.bias], "lr": 1e-3, "weight_decay": 0.0}],
            weight_decay=0.01)
        fwd = lambda img: head(model.visual(img))
        train_tf, eval_tf = CLIP_TRAIN_TF, clip_pre
        clip_params = vis_params + [head.weight, head.bias]
        train_mode = lambda: (model.train(), head.train())
        eval_mode = lambda: (model.eval(), head.eval())
        save_sd = lambda: {"visual": {k: v.detach().cpu().clone() for k, v in model.visual.state_dict().items()},
                           "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
    else:
        model = build_resnet()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        fwd = lambda img: model(img)
        train_tf, eval_tf = TRAIN_TRANSFORM, EVAL_TRANSFORM
        clip_params = list(model.parameters())
        train_mode = lambda: model.train()
        eval_mode = lambda: model.eval()
        save_sd = lambda: {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler() if is_clip else None

    train_ds = TPDDDataset("train", transform=train_tf)
    val_ds = TPDDDataset("validation", transform=eval_tf)
    train_dl = DataLoader(train_ds, BATCH, shuffle=True, num_workers=0, pin_memory=True,
                          worker_init_fn=worker_init_fn)
    val_dl = DataLoader(val_ds, 64, shuffle=False, num_workers=0, pin_memory=True)

    @torch.no_grad()
    def evaluate(loader):
        eval_mode(); correct = tot = 0
        for b in loader:
            pred = fwd(b["image"].to(DEVICE, non_blocking=True)).argmax(1)
            lab = b["label"].to(DEVICE, non_blocking=True)
            correct += int((pred == lab).sum()); tot += int(lab.numel())
        return correct / max(tot, 1)

    best_val, best_test, best_ep, best_sd = -1.0, -1.0, -1, None
    t0 = time.time()
    for ep in range(EPOCHS):
        train_mode()
        for b in train_dl:
            img = b["image"].to(DEVICE, non_blocking=True)
            lab = b["label"].to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if is_clip:
                with torch.cuda.amp.autocast():
                    loss = crit(fwd(img), lab)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss = crit(fwd(img), lab)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
                opt.step()
        sch.step()
        v = evaluate(val_dl)
        improved = v > best_val
        print(f"  [{arm} seed{seed}] ep{ep+1}/{EPOCHS} val={v*100:.2f}%"
              + ("  *best*" if improved else ""), flush=True)
        if improved:
            best_val = v; best_ep = ep + 1
            best_sd = save_sd()
            # test once at best-val is NOT needed here (field eval is the point);
            # record val only; tpdd_test recomputed at eval time if desired.
    blob = {"arm": arm, "seed": seed, "best_ep": best_ep,
            "tpdd_val": round(float(best_val), 4), "tpdd_test": -1.0,
            "epochs": EPOCHS, "state": best_sd}
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)  # atomic: a power cut mid-write leaves the previous file intact
    dt = time.time() - t0
    print(f"  [{arm} seed{seed}] best-val={best_val*100:.2f}% @ep{best_ep} ({dt:.0f}s) -> {path}",
          flush=True)
    del model, opt
    if is_clip:
        del head
    torch.cuda.empty_cache()
    return {"tpdd_val": round(float(best_val), 4), "tpdd_test": -1.0}


# --------------------------------------------------------------------------
# Field evaluation
# --------------------------------------------------------------------------
def load_field_subset():
    labels = json.load(open(os.path.join(REPO, "data", "field", "labels.json")))
    subset = [r for r in labels if r["label"] in FIELD_MAP]
    files = [r["image"] for r in subset]
    y = np.array([FIELD_MAP[r["label"]] for r in subset])
    imgs = [Image.open(os.path.join(REPO, "data", "field", f)).convert("RGB") for f in files]
    return imgs, y, subset


@torch.no_grad()
def field_logits(arm, seed, imgs):
    """Return 16-class logits for the 139 field images using the saved checkpoint."""
    blob = torch.load(ft_path(arm, seed), map_location="cpu")
    is_clip = arm in ("dfn_clip", "laion2b")
    if is_clip:
        model, head, clip_pre = build_clip(CKPTS[arm], grad_ckpt=False)
        model.visual.load_state_dict(blob["state"]["visual"])
        head.load_state_dict(blob["state"]["head"])
        model.eval(); head.eval()
        tf = clip_pre
        fwd = lambda x: head(model.visual(x))
    else:
        model = build_resnet()
        model.load_state_dict(blob["state"]["model"])
        model.eval()
        tf = EVAL_TRANSFORM
        fwd = lambda x: model(x)
    X = torch.stack([tf(im) for im in imgs]).to(DEVICE)
    outs = []
    for i in range(0, len(X), 32):
        outs.append(fwd(X[i:i + 32]))
    return torch.cat(outs).cpu().numpy()


def mcnemar_exact(a, b):
    # Exact McNemar conditions on discordant pairs only (n = b + c),
    # NOT on the full sample size.
    bb = int(np.sum((a == 1) & (b == 0))); cc = int(np.sum((a == 0) & (b == 1)))
    n = bb + cc
    if n == 0:
        return bb, cc, 1.0
    k = min(bb, cc)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return bb, cc, min(p, 1.0)


def main():
    global EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true", help="skip training, reuse .pth")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="override epoch budget (canary)")
    ap.add_argument("--arms", nargs="+", default=ARMS, help="subset of arms (canary)")
    args = ap.parse_args()
    EPOCHS = args.epochs
    seeds = SEEDS[:args.seeds]
    arms = list(args.arms)

    t_start = time.time()
    imgs, y_field, subset = load_field_subset()
    print(f"field subset: {len(imgs)} images, classes "
          f"{dict(collections.Counter(r['label'] for r in subset))}", flush=True)

    # Phase 1: fine-tune (resumable)
    if not args.eval_only:
        print("=== Phase 1: fine-tune on TPDD (16-class, save best-val ckpt) ===", flush=True)
        train_metrics = {}
        for arm in arms:
            for s in seeds:
                train_metrics[f"{arm}|{s}"] = fine_tune(arm, s)
    else:
        train_metrics = {}

    # Phase 2: field evaluation (6-class restricted = primary; full-16 = secondary)
    print("=== Phase 2: field evaluation ===", flush=True)
    field = {}   # arm -> {"per_seed": [...], "best_seed": s, "restricted": [...], "full16": [...]}
    for arm in arms:
        per_seed_val, per_seed_res, per_seed_full = [], [], []
        for s in seeds:
            logits = field_logits(arm, s, imgs)
            # primary: 6-class restricted argmax (mask to IDX)
            sub = logits[:, IDX]                      # (N, 6)
            res_pred = np.array(IDX)[sub.argmax(1)]   # TPDD class index
            # secondary: full 16-class argmax
            full_pred = logits.argmax(1)
            per_seed_val.append(train_metrics.get(f"{arm}|{s}", {}).get("tpdd_val",
                              float(torch.load(ft_path(arm, s), map_location="cpu")["tpdd_val"])))
            per_seed_res.append((res_pred == y_field).astype(int))
            per_seed_full.append((full_pred == y_field).astype(int))
        best_seed = int(seeds[int(np.argmax(per_seed_val))])
        field[arm] = {
            "per_seed_tpdd_val": [round(v, 4) for v in per_seed_val],
            "best_seed_by_tpdd_val": best_seed,
            "field_acc_restricted_per_seed": [round(float(x.mean()), 4) for x in per_seed_res],
            "field_acc_full16_per_seed": [round(float(x.mean()), 4) for x in per_seed_full],
            "field_acc_restricted_mean": round(float(np.mean([x.mean() for x in per_seed_res])), 4),
            "field_acc_full16_mean": round(float(np.mean([x.mean() for x in per_seed_full])), 4),
            "_res_best": per_seed_res[seeds.index(best_seed)],
            "_full_best": per_seed_full[seeds.index(best_seed)],
        }
        print(f"  {arm}: restricted field acc (3 seeds) = "
              f"{field[arm]['field_acc_restricted_mean']*100:.2f}%  "
              f"full16 = {field[arm]['field_acc_full16_mean']*100:.2f}%  "
              f"best_seed={best_seed} (tpdd_val={field[arm]['per_seed_tpdd_val'][seeds.index(best_seed)]:.4f})",
              flush=True)

    # Phase 3: McNemar (best-val seed per arm) + selection-rule transfer test
    maj = max(collections.Counter(y_field.tolist()).items(), key=lambda kv: kv[1])
    base = np.full(len(y_field), maj[0], dtype=np.int64)  # majority-class predictor
    pairwise = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            pa = field[a]["_res_best"]; pb = field[b]["_res_best"]
            bb, cc, p = mcnemar_exact(pa, pb)
            pairwise[f"{a}_vs_{b}"] = {"b": bb, "c": cc, "exact_p": round(p, 5)}

    # selection rule: arm with best TPDD val (dev) vs arm with best field (restricted)
    dev_best = max(arms, key=lambda a: field[a]["per_seed_tpdd_val"][seeds.index(field[a]["best_seed_by_tpdd_val"])])
    field_best = max(arms, key=lambda a: field[a]["field_acc_restricted_mean"])
    rule = {
        "dev_best_arm_by_tpdd_val": dev_best,
        "field_best_arm_restricted": field_best,
        "rule_transfers": dev_best == field_best,
        "note": "dev selection uses TPDD validation only (no field leakage); field_best is "
                "descriptive over 3 seeds; no source-leaf grouping on field images.",
    }

    out = {
        "date": time.strftime("%Y-%m-%d"),
        "purpose": "Fine-tuned-level completion of the S4 field validation chain: fine-tune "
                   "DFN/LAION/ResNet-18 on TPDD dev, save best-val checkpoints, evaluate on the "
                   "same 139 field images / 6-class mapping, paired exact McNemar; test whether "
                   "the TPDD-dev selection rule transfers.",
        "design": {
            "training": "full TPDD train (1295, 16-class); best-val on TPDD validation (138); "
                        "canonical recipes (CLIP vis_lr5e-6/head_lr1e-3 AMP+gradckpt; ResNet-18 "
                        "lr3e-4 ImageNet transforms); 30 ep, batch 32, cosine, AdamW wd0.01",
            "seeds_per_arm": seeds,
            "field_subset_n": int(len(imgs)),
            "field_mapping": "S4-identical FIELD_MAP; primary metric = 6-class-restricted argmax "
                             "(comparable to S4 probe); secondary = full-16 argmax",
            "mcnemar_seed": "best-TPDD-val seed per arm (dev-side selection, no field leakage)",
            "caveat": "exploratory; field images carry no source-leaf grouping; hypothesis-"
                      "generating, not a transfer claim",
        },
        "field_majority_class": maj,
        "field_majority_acc": round(float((base == y_field).mean()), 4),
        "per_class_field_support": {NAMES[i]: int((y_field == i).sum()) for i in IDX},
        "arms": {a: {k: v for k, v in field[a].items() if not k.startswith("_")} for a in arms},
        "pairwise_mcnemar_field_restricted": pairwise,
        "selection_rule_transfer": rule,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "open_clip": open_clip.__version__,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved {OUT}", flush=True)
    print(json.dumps({"arms": out["arms"], "pairwise_mcnemar_field_restricted": pairwise,
                      "selection_rule_transfer": rule}, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()