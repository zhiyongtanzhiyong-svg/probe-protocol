"""Field restricted validation chain (make the self-collected field images test the
model-selection rule instead of only zero-shot prompting).

Pre-registered design, executed on CPU (2026-12-24):
  1. Label mapping fixed BEFORE any evaluation: the 6 field labels that coincide
     by name with TPDD classes (healthy, TMV, black shank, anthracnose, wildfire,
     frog-eye); 139/246 field images.
  2. Models fixed on development data only: validation-selected-C logistic probes
     on frozen TPDD features (DFN-CLIP, LAION-2B, ResNet-18), same C grid /
     80-20 seed-42 protocol as the canonical probe.
  3. The independent field subset (never used for TPDD development) then compares
     the rule-chosen model against the alternatives, with paired exact McNemar.
EXPLORATORY and restricted: probe arms only (full-data fine-tuned checkpoints are
not archived and this machine is CPU-only); field images carry no source-leaf
grouping; results are hypothesis-generating, not a transfer claim.
Writes results/field_probe_chain_20261224.json.
"""
import os, sys, json, math, collections
import numpy as np
import torch
from PIL import Image
from torchvision import models
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "common"))
from dataset import TPDDDataset, EVAL_TRANSFORM  # noqa: E402
import open_clip  # noqa: E402

torch.set_num_threads(12)

# 1. pre-specified mapping field label -> TPDD class index
FIELD_MAP = {"healthy": 6, "烟草花叶病": 12, "烟叶黑胫病": 1,
             "烟草炭疽病": 0, "烟草野火病": 15, "烟草蛙眼病": 4}
IDX = [0, 1, 4, 6, 12, 15]
NAMES = {0: "anthracnose", 1: "black_shank", 4: "frog_eye",
         6: "healthy", 12: "tmv", 15: "wildfire"}

labels = json.load(open(os.path.join(ROOT, "data", "field", "labels.json")))
subset = [r for r in labels if r["label"] in FIELD_MAP]
files = [r["image"] for r in subset]
y_field = np.array([FIELD_MAP[r["label"]] for r in subset])
print(f"field subset: {len(files)} images, classes {dict(collections.Counter(subset and [r['label'] for r in subset]))}")

Xf = torch.stack([EVAL_TRANSFORM(Image.open(os.path.join(ROOT, "data", "field", f)).convert("RGB")) for f in files])

def clip_feats(model, X, bs=16):
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            f = model.encode_image(X[i:i + bs]); f = f / f.norm(dim=-1, keepdim=True)
            outs.append(f)
    return torch.cat(outs).numpy()

@torch.no_grad()
def rn_feats(model, X, bs=32):
    outs = []
    for i in range(0, len(X), bs):
        f = model(X[i:i + bs]).flatten(1); f = f / f.norm(dim=-1, keepdim=True)
        outs.append(f)
    return torch.cat(outs).numpy()

CACHE = "/tmp/verify_cache/field_feats_cache.npz"
field_feats = dict(np.load(CACHE).items()) if os.path.exists(CACHE) else {}
for tag, ck in [("dfn_clip", "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin"),
                ("laion_clip", "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin")]:
    m, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained=os.path.join(ROOT, ck))
    m.eval()
    if tag not in field_feats:
        field_feats[tag] = clip_feats(m, Xf)
        print(f"{tag} field features done", flush=True)
    del m

rn = models.resnet18(weights="IMAGENET1K_V1")
rn = torch.nn.Sequential(*list(rn.children())[:-1])
rn.eval()
if "resnet18" not in field_feats:
    field_feats["resnet18"] = rn_feats(rn, Xf)
    print("resnet18 field features done", flush=True)
np.savez(CACHE, **field_feats)
print("field feature cache saved", flush=True)

# TPDD-side features for the same 6 classes
tr_ds = TPDDDataset(split="train", transform=EVAL_TRANSFORM)
te_ds = TPDDDataset(split="test", transform=EVAL_TRANSFORM)
tr_y = np.asarray(tr_ds.label_ids); te_y = np.asarray(te_ds.label_ids)
tr_idx = np.isin(tr_y, IDX); te_idx = np.isin(te_y, IDX)

tpdd_feats = {}
z = np.load(os.path.join(ROOT, "data", "canonical_clip_features_dfn.npz"))
assert np.array_equal(z["train_y"], tr_y), "dfn cache label order differs"
assert np.array_equal(z["test_y"], te_y), "dfn cache test label order differs"
tpdd_feats["dfn_clip"] = (z["train"][tr_idx], tr_y[tr_idx], z["test"][te_idx], te_y[te_idx])
z = np.load(os.path.join(ROOT, "data", "laion_clip_features_clean.npz"))
assert np.array_equal(z["ytr"], tr_y), "laion cache label order differs from dataset order"
assert np.array_equal(z["yte"], te_y), "laion cache test label order differs"
tpdd_feats["laion_clip"] = (z["Xtr"][tr_idx], tr_y[tr_idx], z["Xte"][te_idx], te_y[te_idx])
Xtr_r = rn_feats(rn, torch.stack([tr_ds[i]["image"] for i in np.where(tr_idx)[0]]))
Xte_r = rn_feats(rn, torch.stack([te_ds[i]["image"] for i in np.where(te_idx)[0]]))
tpdd_feats["resnet18"] = (Xtr_r, tr_y[tr_idx], Xte_r, te_y[te_idx])

# 2. probes fixed on development data only
C_GRID = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000, 3000]
res = {}
for tag, (Xtr, ytr, Xte, yte) in tpdd_feats.items():
    i80, iv = train_test_split(np.arange(len(ytr)), test_size=0.2, random_state=42, stratify=ytr)
    best = None
    for C in C_GRID:  # ascending; strict improvement => ties resolve to lower C
        lr = LogisticRegression(C=C, max_iter=3000).fit(Xtr[i80], ytr[i80])
        a = float((lr.predict(Xtr[iv]) == ytr[iv]).mean())
        if best is None or a > best[1] + 1e-9:
            best = (C, a)
    lr = LogisticRegression(C=best[0], max_iter=3000).fit(Xtr, ytr)
    tpdd_test_acc = float((lr.predict(Xte) == yte).mean())
    pf = lr.predict(field_feats[tag])
    res[tag] = {"C_selected": best[0], "tpdd_val_acc6": round(best[1], 4),
                "tpdd_test_acc6": round(tpdd_test_acc, 4),
                "field_acc": round(float((pf == y_field).mean()), 4),
                "field_preds": pf.tolist()}
    print(tag, res[tag]["C_selected"], res[tag]["field_acc"], flush=True)

# 3. comparison on the independent field subset
def mcnemar_exact(pred_a, pred_b, y):
    # exact two-sided McNemar on per-image CORRECTNESS (multi-class safe).
    # BUGFIX 2026-12-26 (1/2): the field probe is 6-class (preds in {0,1,4,6,12,15}),
    # so the old binary formula bb=#(a==1 & b==0) counted specific class-prediction
    # combos, NOT discordant correctness -- it broke b-c = #(a correct)-#(b correct)
    # (gave 4 instead of 37). Now bb=#(a right & b wrong), cc=#(a wrong & b right).
    # BUGFIX 2026-12-26 (2/2): p uses n=bb+cc (discordant pairs), not n=len(a).
    ca = (pred_a == y); cb = (pred_b == y)
    bb = int(np.sum(ca & ~cb)); cc = int(np.sum(~ca & cb))
    n = bb + cc
    if n == 0:
        return bb, cc, 1.0
    k = min(bb, cc); p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return bb, cc, min(p, 1.0)

maj = max(collections.Counter(y_field.tolist()).items(), key=lambda kv: kv[1])
base = np.array([1 if y == maj[0] else 0 for y in y_field])
out = {
    "design": "pre-specified 6-label mapping; validation-selected-C probes on frozen TPDD features; field subset never used for TPDD development; exploratory, probe arms only; no source-leaf grouping on field images",
    "field_subset_n": int(len(files)),
    "field_majority_class": maj, "field_majority_acc": round(float((y_field == maj[0]).mean()), 4),  # BUGFIX 2026-12-26: was (base==y_field).mean() which compared the 0/1 healthy-indicator to class indices (counted anthracnose, 9/139=0.0647); majority-class accuracy is the fraction of images IN the majority class = 94/139=0.6762
    "arms": {k: {kk: vv for kk, vv in v.items() if kk != "field_preds"} for k, v in res.items()},
    "pairwise_mcnemar_field": {},
    "per_class_field_support": {NAMES[i]: int((y_field == i).sum()) for i in IDX},
}
for a in res:
    for b in res:
        if a < b:
            pa = np.array(res[a]["field_preds"]); pb = np.array(res[b]["field_preds"])
            bb, cc, p = mcnemar_exact(pa, pb, y_field)
            out["pairwise_mcnemar_field"][f"{a}_vs_{b}"] = {"b": bb, "c": cc, "exact_p": float(f"{p:.6g}")}
json.dump(out, open(os.path.join(ROOT, "results", "field_probe_chain_20261224.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "pairwise_mcnemar_field"}, indent=1))
print(json.dumps(out["pairwise_mcnemar_field"], indent=1))
print("saved results/field_probe_chain_20261224.json")