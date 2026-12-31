"""Re-verification of the flagged DFN-CLIP CoOp K=1 cell (21.7% +/- 4.7%, 15 seeds)
from results/coop_official.json, which the manuscript flags as a possible
implementation/cache artifact pending re-verification.

This reruns ONLY dfn_clip, K=1, with the current scripts/experiments/coop_official.py
code path, current feature cache and current 200-view augmented cache, following
the archived loop exactly (same seeds, PromptLearner, SGD/warmup/cosine scheduler,
support seed+500, disjoint val seed+1500, best-val epoch selection). If the
per-seed accuracies reproduce the archived run, the value is not an artifact of
the current code/caches and the pending flag can be lifted; any material
disagreement is reported, not papered over.
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim.lr_scheduler as lrs
from sklearn.linear_model import LogisticRegression

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for d in (os.path.join(REPO, "scripts"), HERE,
          os.path.join(REPO, "scripts", "common"),
          os.path.join(REPO, "scripts", "experiments")):
    if d not in sys.path:
        sys.path.insert(0, d)

import open_clip
import coop_official as co
from lp_plus_plus import CKPT, FEAT_CACHE, load_feature_cache, disjoint_kshot_idx
from coop_experiment import kshot_subset_idx
from dataset import TPDDDataset

OUT = os.environ.get("COOP_K1_REVERIFY_OUT",
                     os.path.join(REPO, "results", "coop_k1_reverify_20261225.json"))
K, N_SEEDS = 1, 15
t0 = time.time()
print(f"Device: {co.DEVICE}", flush=True)

train_ds = TPDDDataset(split="train", transform=co.TRAIN_TRANSFORM)
class_names = [str(n) for n in train_ds.class_names]
y_full = np.asarray(train_ds.label_ids)

name = "dfn_clip"
model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained=CKPT[name])
model = model.to(co.DEVICE).eval()
tok = open_clip.get_tokenizer("ViT-L-14")
X, y, Xte, yte = load_feature_cache(FEAT_CACHE[name])
assert np.array_equal(y, y_full[:len(y)]), "cached feature labels differ from dataset order"
views = np.load(co.AUG_CACHE[name])["views"]
print(f"{name}: features train {X.shape} test {Xte.shape}; views {views.shape}", flush=True)

accs, eps_best, probe = [], [], []
for seed in range(N_SEEDS):
    sup = kshot_subset_idx(y, K, seed + 500)
    val = disjoint_kshot_idx(y, K, sup, seed + 1500)
    torch.manual_seed(seed)
    pl = co.PromptLearner(model, tok, class_names, seed)
    opt = torch.optim.SGD(pl.parameters(), co.LR, momentum=0)
    base = lrs.CosineAnnealingLR(opt, T_max=co.EPOCHS)
    sched = co.ConstantWarmupScheduler(opt, base, co.WARMUP_EPOCH, co.WARMUP_CONS_LR)
    sv = torch.tensor(views[:, sup], device=co.DEVICE)
    sl = torch.tensor(np.asarray(y[sup]), device=co.DEVICE)
    svv = torch.tensor(np.asarray(X[val]), device=co.DEVICE)
    yv_t = torch.tensor(np.asarray(y[val]), device=co.DEVICE)
    Xte_t = torch.tensor(Xte, device=co.DEVICE)
    yte_t = torch.tensor(np.asarray(yte), device=co.DEVICE)
    best_val, best_test, best_ep = -1.0, 0.0, -1
    for ep in range(co.EPOCHS):
        perm = torch.randperm(len(sup), device=co.DEVICE)
        for i in range(0, len(sup), co.BS):
            b = perm[i:i + co.BS]
            imgf = sv[ep % co.N_VIEWS][b].float()
            tf = co.text_encode(model, pl.prompt_tokens(), pl.tokenized)
            logits = model.logit_scale.exp() * (imgf @ tf.T)
            loss = F.cross_entropy(logits, sl[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        with torch.no_grad():
            tf = co.text_encode(model, pl.prompt_tokens(), pl.tokenized)
            lv = model.logit_scale.exp() * (svv.float() @ tf.T)
            at_ = model.logit_scale.exp() * (Xte_t @ tf.T)
            av = float(lv.argmax(1).eq(yv_t).float().mean())
            at = float(at_.argmax(1).eq(yte_t).float().mean())
        if av >= best_val:
            best_val, best_test, best_ep = av, at, ep
    accs.append(round(float(best_test), 4)); eps_best.append(int(best_ep))
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    clf.fit(X[sup], y[sup])
    probe.append(round(float((clf.predict(Xte) == yte).mean()), 4))
    print(f"  K={K} seed {seed:2d}: best ep {best_ep:3d} (val {best_val*100:5.1f}%) -> test {best_test*100:5.1f}%", flush=True)

arch = json.load(open(os.path.join(REPO, "results", "coop_official.json")))["checkpoints"]["dfn_clip"]["K=1"]["coop_official"]
res = {
    "date": "2026-12-25",
    "purpose": "Re-verification of the DFN-CLIP CoOp K=1 cell flagged as pending re-verification in the manuscript (Table tab:main note / head-capacity paragraph).",
    "checkpoint": name, "K": K, "n_seeds": N_SEEDS,
    "protocol": co.__doc__.split("Protocol (mutually comparable")[1].split("Outputs")[0].strip() if "Protocol (mutually comparable" in co.__doc__ else "coop_official.py loop, DFN-CLIP, K=1 only",
    "script": "scripts/experiments/coop_k1_reverify_20261225.py",
    "device": str(co.DEVICE), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "torch": torch.__version__, "open_clip": getattr(open_clip, "__version__", "2.32.0"),
    "feature_cache": FEAT_CACHE[name], "aug_view_cache": co.AUG_CACHE[name],
    "mean": round(float(np.mean(accs)), 4),
    "std": round(float(np.std(accs, ddof=1)), 4),
    "accs": accs, "best_epochs": eps_best, "n_seeds": N_SEEDS,
    "probe_C1": {"mean": round(float(np.mean(probe)), 4),
                 "std": round(float(np.std(probe, ddof=1)), 4), "accs": probe},
    "archived_coop_official": {"mean": arch["mean"], "std": arch["std"],
                               "accs": arch["accs"], "best_epochs": arch["best_epochs"]},
    "comparison": {
        "mean_diff_pp": round((float(np.mean(accs)) - arch["mean"]) * 100, 2),
        "per_seed_abs_diff_pp_max": round(max(abs(a - b) for a, b in zip(accs, arch["accs"])) * 100, 2),
        "n_seeds_within_1pp": int(sum(abs(a - b) <= 0.01 for a, b in zip(accs, arch["accs"]))),
        "n_seeds": N_SEEDS,
    },
    "elapsed_sec": round(time.time() - t0, 1),
}
json.dump(res, open(OUT, "w"), indent=2)
print(f"K=1 reverify: {np.mean(accs)*100:.2f}% +/- {np.std(accs, ddof=1)*100:.2f} (archived {arch['mean']*100:.2f}% +/- {arch['std']*100:.2f}) -> {OUT}", flush=True)
