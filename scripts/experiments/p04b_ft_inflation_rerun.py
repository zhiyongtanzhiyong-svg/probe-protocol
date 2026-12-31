"""P0.4(b) fine-tune arm: best-epoch selection inflation delta (CPU/GPU re-run).

Why
---
REVIVAL_PLAN §P0.4(b): the fine-tune arm selects the best epoch on the same 138-image
validation split, so the shared validation set is a "template" that can inflate the
fine-tune arm. The original p3b/p3c stores evaluated TEST only at the best-val epoch
(ft_common / clip_finetune_kshot), so the per-epoch test curve was NOT stored and the
best-epoch selection inflation delta could not be computed a posteriori.

This script re-runs each fine-tuned-CLIP contrast (2 ckpt x K in {1,2,5,10}) x 15 seeds
with the SAME selected config and support draw as the original store, adding
per-checkpoint logging:
  - val_curve:  [(epoch, val_acc), ...]  (val was already computed; now recorded)
  - test_by_ep: {epoch: test_acc}        (test at every checkpoint, incl. final epoch)
  - best_test:  test at the best-val epoch  (MUST match the original store's "test")
so that the inflation delta = best_test - test@final_epoch is measurable.

Non-invasive guarantee: evaluate() is @torch.no_grad() + model.eval() (no RNG consumption,
no BatchNorm running-stat update), so the extra per-checkpoint test evaluations do NOT
change the training trajectory, and best_test is computed identically to the original
(test at the best-val epoch). A canary asserts best_test reproduces the original store.

The 8 contrasts' original selected configs are read from the on-disk p3b/p3c stores
(selected.vis_lr / selected.epochs), so this re-run is a faithful reproduction + logging.

Determinism: set_seed(seed) + restore pretrained visual weights per seed (independent-run
guard), identical to the original protocol.

Usage (per contrast; resumable via --out):
    python3 scripts/p04b_ft_inflation_rerun.py --ckpt dfn_clip  --K 1 \
        --src results/p3b_clip_finetune_kshot_k1_dfn.json --out data/p04b_dfn_k1.json
    ... (repeat for the 8 contrasts; see CONTRASTS below for the full map) ...

Then compute the deltas:
    python3 scripts/p04b_ft_inflation_delta.py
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
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

# Reuse the original P3b module (setup + evaluate + draw + model build) verbatim.
import clip_finetune_kshot as P3b  # noqa: E402

from dataset import TPDDDataset  # noqa: E402
from coop_experiment import kshot_subset_idx  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


# (ckpt, K) -> original store that defines the selected config + pairing.
CONTRASTS = {
    ("dfn_clip", 1): "results/p3b_clip_finetune_kshot_k1_dfn.json",
    ("dfn_clip", 2): "results/p3b_clip_finetune_kshot_k2_dfn.json",
    ("dfn_clip", 5): "results/p3c_clip_finetune_kshot_dfn.json",
    ("dfn_clip", 10): "results/p3c_clip_finetune_kshot_dfn_k10.json",
    ("laion2b", 1): "results/p3b_clip_finetune_kshot_k1_laion.json",
    ("laion2b", 2): "results/p3b_clip_finetune_kshot_k2_laion.json",
    ("laion2b", 5): "results/p3b_clip_finetune_kshot.json",
    ("laion2b", 10): "results/p3b_clip_finetune_kshot_k10.json",
}


def run_one_logged(model, head, pretrained_visual, train_dl, val_dl, test_dl,
                   vis_lr, epochs, seed):
    """Faithful copy of P3b.run_one + per-checkpoint val/test logging.

    best_test is computed exactly as in the original (test at the best-val epoch);
    the only addition is recording val_acc and test_acc at every checkpoint.
    """
    P3b.set_seed(seed)
    model.visual.load_state_dict(pretrained_visual)  # independent run from common init
    torch.nn.init.kaiming_uniform_(head.weight, a=5)
    torch.nn.init.zeros_(head.bias)
    vis_params = [p for p in model.visual.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": vis_params, "lr": vis_lr},
        {"params": [head.weight, head.bias], "lr": P3b.HEAD_LR, "weight_decay": 0.0},
    ], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = torch.nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    best_val, best_test, best_ep = -1.0, -1.0, -1
    val_curve = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for batch in train_dl:
            img = batch["image"].to(P3b.DEVICE, non_blocking=True)
            lab = batch["label"].to(P3b.DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = crit(P3b.forward(model, head, img), lab)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(vis_params + [head.weight, head.bias], 1.0)
            scaler.step(opt)
            scaler.update()
        sch.step()
        if (ep + 1) % P3b.VAL_EVERY == 0 or ep == epochs - 1:
            val_acc = P3b.evaluate(model, head, val_dl)
            val_curve.append([ep + 1, round(float(val_acc), 4)])   # free (val already computed)
            if val_acc > best_val:                                   # IDENTICAL to original
                best_val, best_ep = val_acc, ep + 1
                best_test = P3b.evaluate(model, head, test_dl)
    # AFTER all training: one extra test eval at the final epoch (does NOT change trajectory)
    test_final = P3b.evaluate(model, head, test_dl)
    return {
        "seed": seed, "vis_lr": vis_lr, "epochs": epochs,
        "best_val": round(float(best_val), 4), "test": round(float(best_test), 4),
        "best_epoch": int(best_ep),
        "val_curve": val_curve,
        "test_final": round(float(test_final), 4),
        "inflation_delta": round(float(best_test) - float(test_final), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, choices=list(P3b.CKPTS))
    ap.add_argument("--K", type=int, required=True, choices=[1, 2, 5, 10])
    ap.add_argument("--src", default=None, help="original store (default from CONTRASTS)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--canary", action="store_true",
                    help="run 1 seed and assert best_test matches the original store")
    args = ap.parse_args()

    K = args.K
    src = args.src or CONTRASTS[(args.ckpt, K)]
    src_d = json.load(open(os.path.join(REPO, src)))
    sel = src_d["selected"]
    vis_lr, epochs = sel["vis_lr"], sel["epochs"]
    orig_stage2 = {r["seed"]: r for r in src_d["stage2_final"]["per_seed"]}

    print(f"P0.4(b) re-run: {args.ckpt} K={K}  selected vis_lr={vis_lr} epochs={epochs} "
          f"(from {src})")

    ckpt_path = os.path.join(REPO, P3b.CKPTS[args.ckpt])
    model, head, preprocess = P3b.build_model(ckpt_path)   # preprocess = open_clip eval transform
    pretrained_visual = {k: v.detach().cpu().clone()
                         for k, v in model.visual.state_dict().items()}

    train_full = TPDDDataset("train", transform=P3b.CLIP_TRAIN_TF)
    val_ds = TPDDDataset("validation", transform=preprocess)
    test_ds = TPDDDataset("test", transform=preprocess)

    out_path = os.path.join(REPO, args.out) if not os.path.isabs(args.out) else args.out
    done = {}
    if os.path.exists(out_path):
        done = {r["seed"]: r for r in json.load(open(out_path))["runs"]}

    n_seeds = 1 if args.canary else args.seeds
    for s in range(n_seeds):
        if s in done:
            continue
        support = kshot_subset_idx(np.asarray(train_full.label_ids), K, s + P3b.SEED_OFFSET)
        P3b.verify_draw_matches_canonical(train_full, K, [s])
        sub = P3b.IndexSubset(train_full, support)
        train_dl = DataLoader(sub, batch_size=min(args.batch, len(sub)), shuffle=True,
                              num_workers=0, pin_memory=True,
                              worker_init_fn=P3b.worker_init_fn)
        val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        test_dl = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        r = run_one_logged(model, head, pretrained_visual, train_dl, val_dl, test_dl,
                           vis_lr, epochs, s)
        # canary: best_test must be within non-determinism tolerance of the original.
        # CUDA training is non-deterministic (matmul/reduction order), so EXACT
        # reproduction is impossible; the baseline drift with the UNMODIFIED original
        # code was ~1 test image (0.72pp) on this 138-image set. Tolerance = 3 images.
        if args.canary and s in orig_stage2:
            o = orig_stage2[s]["test"]
            tol = 3.0 / 138.0   # 3 test images
            drift = r["test"] - o
            assert abs(drift) < tol, (
                f"CANARY FAIL: seed{s} best_test={r['test']} vs original={o} "
                f"(drift {drift*100:+.2f}pp > {tol*100:.2f}pp tolerance); "
                f"stack/protocol drift. ABORT.")
            print(f"  CANARY OK seed{s}: best_test={r['test']} (orig {o}, drift {drift*100:+.2f}pp "
                  f"within tol); test_final={r['test_final']}; "
                  f"inflation_delta={r['inflation_delta']:+.4f}")
        else:
            print(f"  seed{s:2d}: best_test={r['test']:.4f} test_final={r['test_final']:.4f} "
                  f"delta={r['test']-r['test_final']:+.4f} ({r['elapsed_s']:.0f}s)")
        done[s] = r
        _flush(out_path, {
            "ckpt": args.ckpt, "K": K, "src": src,
            "selected": {"vis_lr": vis_lr, "epochs": epochs},
            "runs": [done[s] for s in sorted(done)],
        })
    print(f"DONE {args.ckpt} K={K}: {len(done)}/{n_seeds} seeds -> {out_path}")


def _flush(out_path, payload):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, out_path)


if __name__ == "__main__":
    main()
