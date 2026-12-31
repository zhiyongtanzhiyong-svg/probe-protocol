"""A/B test: field_probe_chain's direct-feed CLIP path vs the canonical cache
path (follow-up to the 12-29 reconciliation).

Question: field_probe_chain_20261224.py extracts FIELD features via
EVAL_TRANSFORM -> encode_image (direct feed), while the TPDD-side features it
probes against come from the canonical caches built by
scripts/figures/canonical_fig_artifacts.py via
EVAL_TRANSFORM -> tensor_to_pil (inverse-norm -> [0,1] -> uint8) -> open_clip
preprocess -> encode_image. Do the two paths differ materially?

Method (all archived artifacts, no retraining of encoders):
  1. Path A (direct) and Path B (canonical round-trip) field features for both
     CLIP checkpoints; per-image cosine(A, B).
  2. Sanity: Path B on TPDD test images vs the archived canonical cache
     (cosine should be ~1 if the cache was built with the pp round-trip).
  3. The exact field_probe_chain probe protocol (validation-selected-C logistic
     probe on frozen TPDD cache features) run on Path A and Path B field
     features; field accuracy delta in pp. Path A must reproduce the archived
     results/field_probe_chain_20261224.json numbers (reproduction check).

Run: python3 scripts/analysis/feature_path_ab_test_20261229.py
(needs checkpoints/, data/field/, data/canonical_clip_features_*.npz;
GPU optional - features/probe are deterministic up to fp device noise)
"""
import os, sys, json
import numpy as np
import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "common"))
from dataset import TPDDDataset, EVAL_TRANSFORM  # noqa: E402
import open_clip  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
FIELD_MAP = {"healthy": 6, "烟草花叶病": 12, "烟叶黑胫病": 1,
             "烟草炭疽病": 0, "烟草野火病": 15, "烟草蛙眼病": 4}
IDX = [0, 1, 4, 6, 12, 15]
C_GRID = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000, 3000]


def tensor_to_pil(t):
    """Exact copy of canonical_fig_artifacts.py tensor_to_pil."""
    a = t.permute(1, 2, 0).cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def probe(Xtr, ytr, Xte, yte, Xfield, y_field):
    """Exact copy of the field_probe_chain_20261224.py probe protocol."""
    i80, iv = train_test_split(np.arange(len(ytr)), test_size=0.2,
                               random_state=42, stratify=ytr)
    best = None
    for C in C_GRID:  # ascending; strict improvement => ties resolve to lower C
        lr = LogisticRegression(C=C, max_iter=3000).fit(Xtr[i80], ytr[i80])
        a = float((lr.predict(Xtr[iv]) == ytr[iv]).mean())
        if best is None or a > best[1] + 1e-9:
            best = (C, a)
    lr = LogisticRegression(C=best[0], max_iter=3000).fit(Xtr, ytr)
    tpdd_test_acc = float((lr.predict(Xte) == yte).mean())
    pf = lr.predict(Xfield)
    return best[0], best[1], tpdd_test_acc, float((pf == y_field).mean()), pf


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = json.load(open(os.path.join(ROOT, "data", "field", "labels.json")))
    subset = [r for r in labels if r["label"] in FIELD_MAP]
    files = [r["image"] for r in subset]
    y_field = np.array([FIELD_MAP[r["label"]] for r in subset])
    Xf = torch.stack([EVAL_TRANSFORM(
        Image.open(os.path.join(ROOT, "data", "field", f)).convert("RGB"))
        for f in files])
    tr_ds = TPDDDataset(split="train", transform=EVAL_TRANSFORM)
    te_ds = TPDDDataset(split="test", transform=EVAL_TRANSFORM)
    tr_y = np.asarray(tr_ds.label_ids)
    te_y = np.asarray(te_ds.label_ids)
    tr_idx = np.isin(tr_y, IDX)
    te_idx = np.isin(te_y, IDX)
    Xte_t = torch.stack([te_ds[i]["image"] for i in np.where(te_idx)[0]]).to(dev)

    out = {"date": "2026-12-29", "device": str(dev), "n_field": len(files),
           "question": "direct-feed (field_probe_chain) vs canonical "
                       "inverse-norm->uint8->pp (cache) CLIP feature path"}
    arms = [
        ("dfn_clip", "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin",
         "data/canonical_clip_features_dfn.npz", "train", "test"),
        ("laion_clip", "checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin",
         "data/laion_clip_features_clean.npz", "Xtr", "Xte"),
    ]
    for tag, ck, npz, trk, tek in arms:
        m, _, pp = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained=os.path.join(ROOT, ck))
        m = m.to(dev).eval()
        with torch.no_grad():
            Xf_d = Xf.to(dev)
            fa = m.encode_image(Xf_d)
            fa = (fa / fa.norm(dim=-1, keepdim=True)).cpu().numpy()
            xb = torch.stack([pp(tensor_to_pil(x)) for x in Xf]).to(dev)
            fb = m.encode_image(xb)
            fb = (fb / fb.norm(dim=-1, keepdim=True)).cpu().numpy()
            fB_tpdd = m.encode_image(Xte_t)
            fB_tpdd = (fB_tpdd / fB_tpdd.norm(dim=-1, keepdim=True)).cpu().numpy()
        z = np.load(os.path.join(ROOT, npz))
        cache_te = z[tek][te_idx]
        cache_te = cache_te / np.linalg.norm(cache_te, axis=-1, keepdims=True)
        cos_cache = float((fB_tpdd * cache_te).sum(-1).mean())
        cos_ab = (fa * fb).sum(-1)
        Xtr_c, ytr_c = z[trk][tr_idx], tr_y[tr_idx]
        Xte_c, yte_c = z[tek][te_idx], te_y[te_idx]
        Ca, va, tta_a, acc_a, _ = probe(Xtr_c, ytr_c, Xte_c, yte_c, fa, y_field)
        Cb, vb, tta_b, acc_b, _ = probe(Xtr_c, ytr_c, Xte_c, yte_c, fb, y_field)
        out[tag] = {
            "field_cosine_A_direct_vs_B_canonical": {
                "mean": round(float(cos_ab.mean()), 6),
                "min": round(float(cos_ab.min()), 6)},
            "tpdd_test_cosine_B_vs_archived_cache": round(cos_cache, 6),
            "probe_A_direct": {"C": Ca, "tpdd_test_acc6": round(tta_a, 4),
                               "field_acc": round(acc_a, 4)},
            "probe_B_canonical": {"C": Cb, "tpdd_test_acc6": round(tta_b, 4),
                                  "field_acc": round(acc_b, 4)},
            "field_acc_delta_pp": round((acc_b - acc_a) * 100, 2),
        }
        print(tag, json.dumps(out[tag]), flush=True)
        del m
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
