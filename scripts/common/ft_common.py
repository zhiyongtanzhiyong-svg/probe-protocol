"""
ft_common.py — shared, RESUMABLE K-shot fine-tune runner for the M2/M13 factorial.

Why one shared runner (not three near-duplicates)
-------------------------------------------------
The three new arms (CLIP ViT-B/32, supervised ViT-L, Tip-Adapter) differ only in *how*
they build the model, *which* parameters they train, and *how* they score a class. The
protocol — the P3b matched-budget contract — is identical for all of them and must NOT
diverge, because the whole point of the factorial is that, at a matched K and budget, only
the arm-specific factor changes. So the protocol lives here, once; each arm is a thin module that only supplies its model/params/forward.

What is enforced here (from plans/protocols/P3B_KSHOT_PREREGISTRATION.md, §2.1/§5):
  * Support draw = coop_experiment.kshot_subset_idx(y, K, seed+500), asserted
    index-identical to paired_kshot_a4.KShotSubset at run time (abort on mismatch).
  * Grid = len(lr_grid) x len(epoch_grid) == 9 (equal size is the fairness contract).
  * Stage 1: 9 configs x 3 seeds, selected on the 138-image VALIDATION split only.
  * Stage 2: the single stage-1 winner re-run from scratch over 15 seeds (0..14).
  * Test evaluated exactly once per run, at the best-val epoch; never used to select.
  * Independent seeds: the backbone is restored to its common pretrained init before every
    seed, and the from-scratch part (head / probe / adapter) is re-initialised; a
    monotonically non-decreasing best_val across seeds is the sequential-warm-start tell
    and is recorded (P3b §2.1, §8).
  * VAL_EVERY=10; batch 32 (capped at support size); AMP; grad-clip 1.0; CosineAnnealingLR
    stepped once per epoch; AdamW.

Resume (断点续跑) — pattern ported from scripts/resnet_grouped5fold_20261205.py
------------------------------------------------------------------------------
Every (stage, cfg, seed) result is checkpointed to a JSON side-file the instant it is
computed (atomic tmp + os.replace). On restart, completed runs are skipped and the rest
resumes. A killed run therefore never loses finished cells.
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
import importlib.util

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from dataset import TPDDDataset, worker_init_fn          # noqa: E402
from coop_experiment import kshot_subset_idx             # noqa: E402

NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_OFFSET = 500
VAL_EVERY = 10
STAGE1_SEEDS = [0, 1, 2]
STAGE2_SEEDS = list(range(15))
SUPPORT_DRAW_NOTE = ("coop_experiment.kshot_subset_idx(y, K, seed+500); asserted "
                     "index-identical to paired_kshot_a4.KShotSubset at run time")


class IndexSubset(Dataset):
    """K-shot support subset of a base dataset (K per class, seed-drawn)."""
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[int(self.indices[i])]


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def verify_draw_matches_canonical(train_ds, K, seeds):
    """Abort unless our K-shot draw equals the one behind the published K-shot rows."""
    spec = importlib.util.spec_from_file_location(
        "_pka", os.path.join(REPO, "scripts", "experiments", "paired_kshot_a4.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    labels = np.asarray(train_ds.label_ids)
    for s in seeds:
        mine = np.sort(kshot_subset_idx(labels, K, s + SEED_OFFSET))
        theirs = np.sort(np.asarray(mod.KShotSubset(train_ds, K, s + SEED_OFFSET).indices))
        assert mine.shape == theirs.shape and bool((mine == theirs).all()), (
            f"K={K} seed={s}: support draw differs from paired_kshot_a4.py; the seed-paired "
            f"comparison would be void. Refusing to run.")
    return True


def _save_ckpt(path, ckpt):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ckpt, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)          # atomic


def _load_ckpt(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@torch.no_grad()
def _evaluate_logits(fwd, loader):
    correct = tot = 0
    for batch in loader:
        pred = fwd(batch["image"].to(DEVICE, non_blocking=True)).argmax(1)
        lab = batch["label"].to(DEVICE, non_blocking=True)
        correct += int((pred == lab).sum())
        tot += int(lab.numel())
    return correct / max(tot, 1)


def _run_single(arm, train_dl, val_dl, test_dl, lr, epochs, seed):
    """One (config, seed) run under the P3b protocol. Returns a result dict (JSON-safe)."""
    set_seed(seed)
    arm.restore_pretrained()      # common pretrained init for the backbone (independent-seed guard)
    arm.reset_scratch()           # re-init the from-scratch part (head / probe / adapter)
    fwd = arm.forward
    opt = torch.optim.AdamW(arm.param_groups(lr), weight_decay=arm.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    trainable = arm.trainable_params()

    best_val, best_test, best_ep = -1.0, -1.0, -1
    t0 = time.time()
    for ep in range(epochs):
        arm.train_mode()
        for batch in train_dl:
            img = batch["image"].to(DEVICE, non_blocking=True)
            lab = batch["label"].to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = crit(fwd(img), lab)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
        sch.step()                                   # once per EPOCH (matches the controls)
        if (ep + 1) % VAL_EVERY == 0 or ep == epochs - 1:
            arm.eval_mode()
            val_acc = _evaluate_logits(fwd, val_dl)
            if val_acc > best_val:
                best_val, best_ep = val_acc, ep + 1
                best_test = _evaluate_logits(fwd, test_dl)   # test exactly once at best-val
    return {"seed": seed, "lr": lr, "epochs": epochs,
            "best_val": round(float(best_val), 4), "test": round(float(best_test), 4),
            "best_epoch": int(best_ep), "elapsed_s": round(time.time() - t0, 1)}


def run_arm(arm, K, batch=32, out=None, ckpt_path=None, canary=False):
    """Run one arm at one K: stage-1 search (9 cfg x 3 seeds) -> stage-2 (winner x 15 seeds).

    canary=True: end-to-end smoke test — 1 config x 1 seed, stage-1 only, no stage-2.
    Used for the pre-run validation gate: proves build/forward/eval/JSON/resume work
    without spending the full 42-run budget.
    """
    out = out or (os.path.join(REPO, f"data/{arm.name}_canary_k{K}.json") if canary
                  else os.path.join(REPO, f"data/{arm.name}_kshot_k{K}.json"))
    ckpt_path = ckpt_path or os.path.join(REPO, "data", f".ckpt_{arm.name}_k{K}_canary.json"
                                          if canary else f".ckpt_{arm.name}_k{K}.json")

    lr_grid = list(arm.lr_grid)
    epoch_grid = list(arm.epoch_grid)
    grid = [{"lr": lr, "epochs": ep} for lr in lr_grid for ep in epoch_grid]
    assert len(grid) == 9, "grid size is the fairness contract (P3b §5); do not change silently"
    if canary:
        grid = grid[:1]
    s1_seeds = [0] if canary else STAGE1_SEEDS

    t0 = time.time()
    print(f"[{arm.name}] K={K} grid={len(grid)} device={DEVICE} "
          f"stage1={STAGE1_SEEDS} stage2={len(STAGE2_SEEDS)} seeds", flush=True)

    arm.build()
    train_full = TPDDDataset("train", transform=arm.train_transform)
    verify_draw_matches_canonical(train_full, K, [0, 1, 2, 7, 14])
    labels = np.asarray(train_full.label_ids)

    val_dl = DataLoader(TPDDDataset("validation", transform=arm.eval_transform),
                        batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_dl = DataLoader(TPDDDataset("test", transform=arm.eval_transform),
                         batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    def train_loader(seed):
        idx = kshot_subset_idx(labels, K, seed + SEED_OFFSET)
        sub = IndexSubset(train_full, idx)
        return DataLoader(sub, batch_size=min(batch, len(sub)), shuffle=True,
                          num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn)

    ck = _load_ckpt(ckpt_path) or {"completed_runs": {}, "stage1": {}}

    # ---- Stage 1: search on VALIDATION ONLY. ----
    for cfg in grid:
        key_cfg = f"lr={cfg['lr']},ep={cfg['epochs']}"
        val_accs = []
        for s in s1_seeds:
            rk = f"s1:{key_cfg}:seed{s}"
            if rk in ck["completed_runs"]:
                val_accs.append(ck["completed_runs"][rk]["best_val"])
                continue
            r = _run_single(arm, train_loader(s), val_dl, test_dl, cfg["lr"], cfg["epochs"], s)
            ck["completed_runs"][rk] = r
            _save_ckpt(ckpt_path, ck)
            val_accs.append(r["best_val"])
            print(f"  {key_cfg:22s} seed{s}: val={r['best_val']*100:.2f}% "
                  f"test={r['test']*100:.2f}% ({r['elapsed_s']}s)", flush=True)
        ck["stage1"][key_cfg] = {"mean_best_val": round(float(np.mean(val_accs)), 4)}
        _save_ckpt(ckpt_path, ck)

    if canary:
        r0 = ck["completed_runs"][f"s1:{key_cfg}:seed0"]
        res = {"canary": True, "arm": arm.name, "arch": arm.describe(), "K": K,
               "config": grid[0], "seed": 0, "best_val": r0["best_val"], "test": r0["test"],
               "elapsed_s": r0["elapsed_s"], "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"\nCANARY OK {arm.name} K={K} cfg={grid[0]} val={r0['best_val']*100:.1f}% "
              f"test={r0['test']*100:.1f}% ({r0['elapsed_s']}s)")
        print("saved", out, flush=True)
        return res

    best_key = max(ck["stage1"], key=lambda k: ck["stage1"][k]["mean_best_val"])
    lr_b, ep_b = (float(x.split("=")[1]) for x in best_key.split(","))
    ep_b = int(ep_b)
    print(f"  -> stage-1 winner: {best_key} "
          f"(mean val {ck['stage1'][best_key]['mean_best_val']*100:.2f}%)", flush=True)

    # ---- Stage 2: winner re-run from scratch, full 15 seeds. ----
    final = []
    for s in STAGE2_SEEDS:
        rk = f"s2:lr={lr_b},ep={ep_b}:seed{s}"
        if rk in ck["completed_runs"]:
            final.append(ck["completed_runs"][rk])
            continue
        r = _run_single(arm, train_loader(s), val_dl, test_dl, lr_b, ep_b, s)
        ck["completed_runs"][rk] = r
        _save_ckpt(ckpt_path, ck)
        final.append(r)
        print(f"  final seed {s:2d}: val={r['best_val']*100:.2f}% test={r['test']*100:.2f}% "
              f"({r['elapsed_s']}s)", flush=True)

    accs = [r["test"] for r in final]
    bvals = [r["best_val"] for r in final]
    best_val_monotonic = all(bvals[i] <= bvals[i + 1] for i in range(len(bvals) - 1))
    n_support = int(len(kshot_subset_idx(labels, K, SEED_OFFSET)))

    import open_clip
    res = {
        "date": time.strftime("%Y-%m-%d"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "open_clip": open_clip.__version__,
        "transformers": __import__("transformers").__version__,
        "arch": arm.describe(),
        "K": K, "n_classes": NC, "seed_offset": SEED_OFFSET,
        "support_draw": SUPPORT_DRAW_NOTE, "n_support": n_support,
        "val_every_epochs": VAL_EVERY, "weight_decay": arm.wd,
        "grid": grid,
        "stage1_search": ck["stage1"],
        "selected": {"lr": lr_b, "epochs": ep_b,
                     "mean_best_val": ck["stage1"][best_key]["mean_best_val"]},
        "stage2_final": {
            "n_seeds": len(final),
            "per_seed": final,
            "accs": accs,
            "mean": round(float(np.mean(accs)), 6),
            "std": round(float(np.std(accs, ddof=1)), 6),
            "sem": round(float(np.std(accs, ddof=1) / np.sqrt(len(final))), 6),
        },
        "best_val_monotonic_nondecreasing": bool(best_val_monotonic),
        "elapsed_s": round(time.time() - t0, 1),
        "protocol": "P3b matched-budget (see plans/protocols/P3B_KSHOT_PREREGISTRATION.md) via ft_common.py",
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\n=== {arm.name} K={K} ===")
    print(f"  stage-2 mean = {res['stage2_final']['mean']*100:.2f}% +/- "
          f"{res['stage2_final']['std']*100:.2f}% (n={len(final)})")
    print(f"  best_val monotonic non-decreasing = {best_val_monotonic} "
          f"(True is the warm-start-bug tell)")
    print(f"saved {out}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Arm protocol. An arm is any object exposing the attributes/methods below;
# the scripts/arm_*.py modules each provide one.
#
#   name            str            output stem
#   describe()      -> str         recorded as "arch" in the JSON
#   meta            dict           extra provenance, merged into the JSON (optional)
#   lr_grid         list[float]    3 backbone LRs (grid = lr_grid x epoch_grid == 9)
#   epoch_grid      list[int]      default [30, 100, 300]
#   wd              float          AdamW weight decay for the backbone group
#   train_transform            torchvision transform for the K-shot support images
#   eval_transform             torchvision transform for val/test (arm's own normalization)
#   build()         -> None       build self.model on DEVICE (and precompute any constants)
#   param_groups(lr)-> list[dict] optimizer param groups for a given backbone lr
#   reset_scratch() -> None       re-init the from-scratch part (head/probe/adapter)
#   restore_pretrained() -> None restore the backbone to its common pretrained init
#   forward(img)    -> Tensor(., NC)   logits
#   trainable_params() -> [Tensor]     params to clip gradients on
#   train_mode() / eval_mode() -> None
# ---------------------------------------------------------------------------
EPOCH_GRID_DEFAULT = [30, 100, 300]


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=None)
    return ap


if __name__ == "__main__":
    # `python ft_common.py --list` is not valid; arms are run via their own scripts.
    print("ft_common.py is a library; run scripts/arm_<name>_kshot.py instead.")
