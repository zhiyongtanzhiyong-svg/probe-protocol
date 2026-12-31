"""Laptop-faithful A/B test.

The archived field-probe numbers (results/field_probe_chain_20261224.json:
DFN 0.8345 / LAION 0.5683 / ResNet 0.5324) were produced ON THIS LAPTOP on
2026-12-24 (see /tmp/verify_cache/field_chain.log) from field features
extracted via the direct path (EVAL_TRANSFORM -> encode_image) and cached in
/tmp/verify_cache/field_feats_cache.npz. The TPDD-side features come from the
canonical caches built via the round-trip path (inverse-norm -> uint8 ->
open_clip pp -> encode_image).

This script, run on the laptop (the environment that produced the archive):
  1. Reproduction check: probe with the ARCHIVED field-cache features + the
     canonical TPDD caches -> must reproduce C=30/0.8345 (DFN), C=10/0.5683
     (LAION).
  2. Fresh extraction on the current laptop environment: path A (direct) and
     path B (canonical round-trip) for both checkpoints; cosines
     archive-vs-A, archive-vs-B, A-vs-B (field), B-vs-TPDD-cache (sanity).
  3. Probe with fresh A and fresh B field features -> the faithful
     path-sensitivity delta.
CPU only, ~10 min. Writes /tmp/ab_laptop_results.json.
"""
import os, sys, json
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'common'))
from dataset import TPDDDataset, EVAL_TRANSFORM  # noqa: E402
import open_clip  # noqa: E402
import sklearn  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

torch.set_num_threads(12)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
FIELD_MAP = {"healthy": 6, "烟草花叶病": 12, "烟叶黑胫病": 1,
             "烟草炭疽病": 0, "烟草野火病": 15, "烟草蛙眼病": 4}
IDX = [0, 1, 4, 6, 12, 15]
C_GRID = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000, 3000]


def tensor_to_pil(t):
    a = t.permute(1, 2, 0).cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def probe(Xtr, ytr, Xte, yte, Xfield, y_field):
    i80, iv = train_test_split(np.arange(len(ytr)), test_size=0.2,
                               random_state=42, stratify=ytr)
    best = None
    for C in C_GRID:
        lr = LogisticRegression(C=C, max_iter=3000).fit(Xtr[i80], ytr[i80])
        a = float((lr.predict(Xtr[iv]) == ytr[iv]).mean())
        if best is None or a > best[1] + 1e-9:
            best = (C, a)
    lr = LogisticRegression(C=best[0], max_iter=3000).fit(Xtr, ytr)
    tta = float((lr.predict(Xte) == yte).mean())
    pf = lr.predict(Xfield)
    return best[0], best[1], tta, float((pf == y_field).mean()), pf


def cos_stats(A, B):
    An = A / np.linalg.norm(A, axis=-1, keepdims=True)
    Bn = B / np.linalg.norm(B, axis=-1, keepdims=True)
    c = (An * Bn).sum(-1)
    return round(float(c.mean()), 6), round(float(c.min()), 6)


def main():
    print('torch', torch.__version__, '| open_clip', open_clip.__version__,
          '| sklearn', sklearn.__version__, flush=True)
    zc = np.load('/tmp/verify_cache/field_feats_cache.npz')
    arch = {k: zc[k] for k in zc.files}
    print('archive field cache:', {k: arch[k].shape for k in arch}, flush=True)

    labels = json.load(open(os.path.join(ROOT, 'data', 'field', 'labels.json')))
    subset = [r for r in labels if r['label'] in FIELD_MAP]
    files = [r['image'] for r in subset]
    y_field = np.array([FIELD_MAP[r['label']] for r in subset])
    Xf = torch.stack([EVAL_TRANSFORM(
        Image.open(os.path.join(ROOT, 'data', 'field', f)).convert('RGB'))
        for f in files])
    print('field images:', tuple(Xf.shape), flush=True)

    tr_ds = TPDDDataset(split='train', transform=EVAL_TRANSFORM)
    te_ds = TPDDDataset(split='test', transform=EVAL_TRANSFORM)
    tr_y = np.asarray(tr_ds.label_ids)
    te_y = np.asarray(te_ds.label_ids)
    tr_idx = np.isin(tr_y, IDX)
    te_idx = np.isin(te_y, IDX)
    Xte_t = torch.stack([te_ds[i]['image'] for i in np.where(te_idx)[0]])

    out = {'date': '2026-12-29', 'host': 'laptop (archive-production env)',
           'torch': torch.__version__, 'open_clip': open_clip.__version__,
           'sklearn': sklearn.__version__, 'device': 'cpu', 'n_field': len(files)}
    arms = [
        ('dfn_clip', 'checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin',
         'data/canonical_clip_features_dfn.npz', 'train', 'test'),
        ('laion_clip', 'checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin',
         'data/laion_clip_features_clean.npz', 'Xtr', 'Xte'),
    ]
    for tag, ck, npz, trk, tek in arms:
        z = np.load(os.path.join(ROOT, npz))
        Xtr_c, ytr_c = z[trk][tr_idx], tr_y[tr_idx]
        Xte_c, yte_c = z[tek][te_idx], te_y[te_idx]
        cache_te = z[tek][te_idx]
        fa_arch = arch[tag]
        Ca, va, tta_a, acc_arch, _ = probe(Xtr_c, ytr_c, Xte_c, yte_c, fa_arch, y_field)
        print(tag, 'repro (archive field feats):', Ca, round(tta_a, 4), round(acc_arch, 4), flush=True)

        m, _, pp = open_clip.create_model_and_transforms(
            'ViT-L-14', pretrained=os.path.join(ROOT, ck))
        m.eval()
        with torch.no_grad():
            fa = m.encode_image(Xf)
            fa = (fa / fa.norm(dim=-1, keepdim=True)).numpy()
            xb = torch.stack([pp(tensor_to_pil(x)) for x in Xf])
            fb = m.encode_image(xb)
            fb = (fb / fb.norm(dim=-1, keepdim=True)).numpy()
            fB_tpdd = m.encode_image(Xte_t)
            fB_tpdd = (fB_tpdd / fB_tpdd.norm(dim=-1, keepdim=True)).numpy()
        del m
        caA = cos_stats(fa_arch, fa)
        caB = cos_stats(fa_arch, fb)
        cAB = cos_stats(fa, fb)
        cBcache = cos_stats(fB_tpdd, cache_te)
        Cf, vf, tta_f, acc_A, _ = probe(Xtr_c, ytr_c, Xte_c, yte_c, fa, y_field)
        Cg, vg, tta_g, acc_B, _ = probe(Xtr_c, ytr_c, Xte_c, yte_c, fb, y_field)
        out[tag] = {
            'repro_archive_field_feats': {'C': Ca, 'tpdd_test_acc6': round(tta_a, 4),
                                          'field_acc': round(acc_arch, 4)},
            'cosine_archive_vs_freshA': {'mean': caA[0], 'min': caA[1]},
            'cosine_archive_vs_freshB': {'mean': caB[0], 'min': caB[1]},
            'cosine_freshA_vs_freshB': {'mean': cAB[0], 'min': cAB[1]},
            'cosine_freshB_vs_tpdd_cache': cBcache[0],
            'fresh_A_probe': {'C': Cf, 'field_acc': round(acc_A, 4)},
            'fresh_B_probe': {'C': Cg, 'field_acc': round(acc_B, 4)},
            'delta_B_minus_A_pp': round((acc_B - acc_A) * 100, 2),
            'delta_freshB_minus_archive_pp': round((acc_B - acc_arch) * 100, 2),
        }
        print(tag, json.dumps(out[tag]), flush=True)
    json.dump(out, open('/tmp/ab_laptop_results.json', 'w'), indent=1)
    print('saved /tmp/ab_laptop_results.json')


if __name__ == '__main__':
    main()
