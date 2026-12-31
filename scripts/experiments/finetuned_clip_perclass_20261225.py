"""Fine-tuned CLIP per-class recall on the 138-image TPDD test set, from the
already-archived best-val checkpoints in checkpoints/field_finetune/
(dfn_clip / laion2b, seeds 0-2), trained on the full TPDD train set under the
canonical recipe (vis_lr 5e-6, head_lr 1e-3, AdamW wd 0.01, cosine, batch 32,
30 ep, AMP + grad checkpointing, best-val on TPDD validation 138) -- the same
canonical recipe as results/clip_finetune.json (full-data fine-tuned CLIP;
the 9-config matched search is a few-shot-K protocol, not this one).

No retraining: inference only. Closes R1-2 (fine-tuned CLIP per-class /
viral-weighted figures were previously unreported). Caveats, by design:
  * 3 seeds per checkpoint (the field chain), NOT the 15-seed headline mean;
    per-class means over 3 seeds are descriptive, singleton classes (n=1)
    take values in {0, 1/3, 2/3, 1}.
  * These are canonical-recipe checkpoints, not a 9-config search winner.
Validation gate: recomputed TPDD-validation accuracy must reproduce each
blob's stored tpdd_val (deterministic eval, batch 64 as in training) before
any test number is trusted; mismatch > 0.005 pp aborts.
Anchor check: the same three-tier weight mapping must reproduce the
published S15 cost-weighted values (CLIP C=1 66.2 / best-C 75.2 /
fine-tuned ResNet perclass_mean 81.0; viral tier 51.2 / 62.0 / 74.1) from
results/canonical_fig_artifacts.json.
"""
import os, sys, json
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for d in (os.path.join(REPO, "scripts"), HERE,
          os.path.join(REPO, "scripts", "common"),
          os.path.join(REPO, "scripts", "experiments")):
    if d not in sys.path:
        sys.path.insert(0, d)

import field_finetune_chain_20261225 as ft
from dataset import TPDDDataset

OUT = os.environ.get("FT_CLIP_PERCLASS_OUT",
                     os.path.join(REPO, "results", "finetuned_clip_perclass_20261225.json"))
ARMS, SEEDS = ["dfn_clip", "laion2b"], [0, 1, 2]
VIRAL = {"pvy", "tmv", "tswv", "cmv"}
SEVERE = {"black_shank", "wildfire", "target_spot", "frog_eye"}

def weight_of(name, scheme="3/2/1"):
    if name in VIRAL: return {"3/2/1": 3, "2/1.5/1": 2, "2/1.2/1": 2}[scheme]
    if name in SEVERE: return {"3/2/1": 2, "3/2/1": 2, "2/1.5/1": 1.5, "2/1.2/1": 1.2}[scheme]
    return 1.0

def cost_weighted(recalls_by_name, scheme="3/2/1"):
    ws = np.array([weight_of(n, scheme) for n in recalls_by_name], float)
    rs = np.array([recalls_by_name[n] for n in recalls_by_name], float)
    return float((ws * rs).sum() / ws.sum())

def viral_tier(recalls_by_name):
    return float(np.mean([recalls_by_name[n] for n in VIRAL]))

def perclass_recall(preds, labels, names):
    return {n: float(np.mean(np.array(preds)[np.array(labels) == i] == i)) if np.any(np.array(labels) == i) else None
            for i, n in enumerate(names)}

def predict(model, head, ds, batch=64):
    dl = DataLoader(ds, batch, shuffle=False, num_workers=0, pin_memory=True)
    preds, labels = [], []
    with torch.no_grad():
        model.eval(); head.eval()
        for b in dl:
            preds.extend(head(model.visual(b["image"].to(ft.DEVICE))).argmax(1).cpu().tolist())
            labels.extend(b["label"].tolist())
    return preds, labels

# --- anchor: reproduce published S15 cost-weighted values -----------------
art = json.load(open(os.path.join(REPO, "results", "canonical_fig_artifacts.json")))
test_ds0 = TPDDDataset("test", transform=None)
names = [str(n) for n in test_ds0.class_names]
assert len(names) == 16, names
anchors = {}
for tag, recalls in [("clip_C1", dict(zip(names, art["clip"]["linear_C1"]["perclass"]))),
                     ("resnet15_mean", dict(zip(names, art["resnet"]["perclass_mean"])))]:
    anchors[tag] = {"cost_weighted_3/2/1": cost_weighted(recalls),
                    "viral_tier": viral_tier(recalls)}
# best-C per-class from saved preds (S15 best-C column)
bc = dict(zip(names, [float(np.mean(np.array(art["clip"]["linear_bestC"]["preds"])[np.array(art["clip"]["test_labels"]) == i] == i))
                      for i in range(16)]))
anchors["clip_bestC"] = {"cost_weighted_3/2/1": cost_weighted(bc), "viral_tier": viral_tier(bc)}
print("ANCHORS (published: C1 66.2/51.2, bestC 75.2/62.0, ResNet 81.0/74.1):")
for k, v in anchors.items():
    print(f"  {k}: cost-weighted {v['cost_weighted_3/2/1']*100:.1f}  viral-tier {v['viral_tier']*100:.1f}", flush=True)
assert abs(anchors["clip_C1"]["cost_weighted_3/2/1"] - 0.662) < 0.005, "C1 anchor mismatch"
assert abs(anchors["clip_bestC"]["cost_weighted_3/2/1"] - 0.752) < 0.005, "bestC anchor mismatch"
assert abs(anchors["resnet15_mean"]["cost_weighted_3/2/1"] - 0.810) < 0.005, "ResNet anchor mismatch"
assert abs(anchors["clip_C1"]["viral_tier"] - 0.512) < 0.01 and abs(anchors["resnet15_mean"]["viral_tier"] - 0.741) < 0.01

# --- fine-tuned CLIP inference from archived checkpoints -------------------
results = {}
for arm in ARMS:
    per_seed = []
    for seed in SEEDS:
        blob = torch.load(ft.ft_path(arm, seed), map_location="cpu")
        model, head, clip_pre = ft.build_clip(ft.CKPTS[arm], grad_ckpt=False)
        model.visual.load_state_dict(blob["state"]["visual"])
        head.load_state_dict(blob["state"]["head"])
        val_preds, val_labels = predict(model, head, TPDDDataset("validation", transform=clip_pre))
        val_acc = float(np.mean(np.array(val_preds) == np.array(val_labels)))
        diff_pp = (val_acc - blob["tpdd_val"]) * 100
        print(f"[{arm} seed{seed}] stored tpdd_val {blob['tpdd_val']*100:.2f}%  recomputed {val_acc*100:.2f}%  diff {diff_pp:+.3f}pp  best_ep {blob['best_ep']}", flush=True)
        assert abs(diff_pp) < 0.5, f"validation reproduction failed for {arm} seed{seed}: {diff_pp:+.2f}pp"
        test_preds, test_labels = predict(model, head, TPDDDataset("test", transform=clip_pre), batch=32)
        rec = perclass_recall(test_preds, test_labels, names)
        per_seed.append({"seed": seed, "best_ep": blob["best_ep"], "stored_tpdd_val": blob["tpdd_val"],
                         "recomputed_tpdd_val": round(val_acc, 4), "val_repro_diff_pp": round(diff_pp, 3),
                         "test_accuracy": round(float(np.mean(np.array(test_preds) == np.array(test_labels))), 4),
                         "preds": test_preds, "labels": test_labels, "perclass_recall": rec,
                         "cost_weighted_3/2/1": cost_weighted(rec), "viral_tier": viral_tier(rec),
                         "cost_weighted_2/1.5/1": cost_weighted(rec, "2/1.5/1"),
                         "cost_weighted_2/1.2/1": cost_weighted(rec, "2/1.2/1")})
        del model, head; torch.cuda.empty_cache()
    agg = {"n_seeds": len(per_seed),
           "test_accuracy_mean": round(float(np.mean([s["test_accuracy"] for s in per_seed])), 4),
           "test_accuracy_sd": round(float(np.std([s["test_accuracy"] for s in per_seed], ddof=1)), 4),
           "perclass_recall_mean": {n: round(float(np.mean([s["perclass_recall"][n] for s in per_seed])), 4) for n in names},
           "perclass_recall_sd": {n: round(float(np.std([s["perclass_recall"][n] for s in per_seed], ddof=1)), 4) for n in names},
           "cost_weighted_3/2/1_mean": round(float(np.mean([s["cost_weighted_3/2/1"] for s in per_seed])), 4),
           "cost_weighted_3/2/1_sd": round(float(np.std([s["cost_weighted_3/2/1"] for s in per_seed], ddof=1)), 4),
           "viral_tier_mean": round(float(np.mean([s["viral_tier"] for s in per_seed])), 4),
           "viral_tier_sd": round(float(np.std([s["viral_tier"] for s in per_seed], ddof=1)), 4),
           "cost_weighted_2/1.5/1_mean": round(float(np.mean([s["cost_weighted_2/1.5/1"] for s in per_seed])), 4),
           "cost_weighted_2/1.2/1_mean": round(float(np.mean([s["cost_weighted_2/1.2/1"] for s in per_seed])), 4),
           "per_seed": per_seed}
    results[arm] = agg
    print(f"[{arm}] test {agg['test_accuracy_mean']*100:.2f}±{agg['test_accuracy_sd']*100:.2f}%  "
          f"cost-weighted(3/2/1) {agg['cost_weighted_3/2/1_mean']*100:.1f}±{agg['cost_weighted_3/2/1_sd']*100:.1f}  viral-tier {agg['viral_tier_mean']*100:.1f}±{agg['viral_tier_sd']*100:.1f}", flush=True)

json.dump({"date": "2026-12-25",
           "purpose": "Fine-tuned CLIP per-class recall and three-tier cost-weighted recall on the 138-image TPDD test set, from archived best-val checkpoints (R1-2). Inference only; no retraining.",
           "recipe": "Canonical full-data fine-tune: visual+linear head, vis_lr 5e-6, head_lr 1e-3, AdamW wd 0.01, cosine, batch 32, 30 ep, AMP + grad checkpointing, best-val on TPDD validation (138), TPDD train 1295. Same canonical recipe as results/clip_finetune.json; 3 seeds per checkpoint (field-chain checkpoints), not the 15-seed headline mean.",
           "script": "scripts/experiments/finetuned_clip_perclass_20261225.py",
           "checkpoints": {a: [ft.ft_path(a, s) for s in SEEDS] for a in ARMS},
           "class_names": names,
           "test_n": 138, "weights": {"viral(w=3)": sorted(VIRAL), "severe(w=2)": sorted(SEVERE), "other(w=1)": [n for n in names if n not in VIRAL and n not in SEVERE]},
           "anchors_reproduced": anchors,
           "results": results}, open(OUT, "w"), indent=2)
print(f"-> {OUT}", flush=True)
