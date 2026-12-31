"""
Grouped 5-fold CV with CORRECTED source-leaf grouping key.

Fixes the grouping-key defect in grouped_split_probe_20261202.py / resnet_grouped_split_20261202.py:
the old key concatenated the TV prefix with the IMG number (TV6_x_IMG_yyy != TV3_x_IMG_yyy), so TV6
crop fragments of a TV3 whole leaf were NOT grouped with it. Corrected key: (class, IMG_number) only.

Design:
- Group key = (label, IMG_NNNN) extracted from the filename; synthetic augmentations (_aug, _paste, __on__)
  travel with their base photograph automatically because they share the IMG number.
- 5-fold StratifiedGroupKFold over the FULL 1,571-image pool (all splits merged), groups never cross folds.
- Arms: (a) frozen CLIP probe (DFN canonical features + LAION clean features), C-grid per fold,
  C selected on the fold's validation partition; (b) fine-tuned ResNet-18 (9-config grid, stage-1 3 seeds,
  stage-2 15 seeds) -- GPU, run separately via resnet_grouped5fold_20261205.py.
- Reports per-fold test accuracy (mean +/- sd), zero-crossing assertion log, and group manifest.

Output: results/grouped5fold_probe_20261205.json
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
import os, json, re, sys, time
import numpy as np
from collections import defaultdict, Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'grouped5fold_probe_20261205.json')
MANIFEST_OUT = os.path.join(DATA, 'grouped5fold_manifest_20261205.json')

CLASSES = ['anthracnose','black_shank','brown_spot','cmv','frog_eye','genetic_abnormality',
           'healthy','nematodes','potato_tuber_moth','pvy','sunscald','target_spot',
           'tmv','tswv','weather_fleck','wildfire']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
C_GRID = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
N_FOLDS = 5
SEED = 42

def get_group_key(image_path, label):
    """CORRECTED key: (class, IMG_number). TV prefix deliberately EXCLUDED so that TV6 crops
    group with their TV3 whole-leaf source. Synthetic augmentations share the IMG number and
    therefore travel with the base photograph."""
    basename = os.path.basename(image_path)
    name = os.path.splitext(basename)[0]
    m = re.search(r'IMG_(\d+)', name)
    if m:
        return (label, m.group(1))
    return (label, name)

def load_all():
    items = []
    for split in ['train', 'test', 'validation']:
        with open(os.path.join(DATA, 'tpdd', split, 'labels.json')) as f:
            for it in json.load(f):
                items.append((it['image'], it['label'], split))
    return items

def load_features():
    """Return (dfn, laion, val) feature stores."""
    dfn = np.load(os.path.join(DATA, 'canonical_clip_features_dfn.npz'), allow_pickle=True)
    laion = np.load(os.path.join(DATA, 'clip_features_laion_clean.npz'), allow_pickle=True)
    val = np.load(os.path.join(DATA, 'val_features_dfn.npz'), allow_pickle=True)
    return (dfn, laion, val)

def build_feat_index(stores, ckpt_name):
    """Map image path -> ('train'|'test'|'val', row) for a given checkpoint store."""
    idx = {}
    tr_items = json.load(open(os.path.join(DATA, 'tpdd', 'train', 'labels.json')))
    for i, it in enumerate(tr_items):
        idx[it['image']] = ('train', i)
    te_items = json.load(open(os.path.join(DATA, 'tpdd', 'test', 'labels.json')))
    for i, it in enumerate(te_items):
        idx[it['image']] = ('test', i)
    va_items = json.load(open(os.path.join(DATA, 'tpdd', 'validation', 'labels.json')))
    for i, it in enumerate(va_items):
        idx[it['image']] = ('val', i)
    return idx

def get_feat_row(stores, ckpt_name, where, i):
    d, laion, val = stores
    if ckpt_name == 'dfn_clip':
        if where == 'train': return d['train'][i]
        if where == 'test': return d['test'][i]
        if where == 'val': return val['features'][i]
    elif ckpt_name == 'laion2b':
        if where == 'train': return laion['train_feats'][i]
        if where == 'test': return laion['test_feats'][i]
        if where == 'val':
            # LAION validation features not stored separately; use DFN val store as proxy? NO --
            # LAION val features must be extracted. For probe CV we use the fold's own validation
            # partition from the TRAINING pool for C-selection, so 'val' rows come from train block.
            return d['train'][i]  # placeholder; not used (see below)
    return None

def main():
    t0 = time.time()
    items = load_all()
    print(f"Total images: {len(items)}", flush=True)

    # ---- corrected grouping ----
    groups = defaultdict(list)
    for img, label, split in items:
        groups[get_group_key(img, label)].append((img, label, split))
    print(f"Groups under corrected key (class, IMG#): {len(groups)}", flush=True)

    # group -> majority class
    group_class = {g: Counter(l for _, l, _ in m).most_common(1)[0][0] for g, m in groups.items()}
    group_sizes = {g: len(m) for g, m in groups.items()}

    # ---- StratifiedGroupKFold over the full pool ----
    # Build arrays in a deterministic order
    paths = [it[0] for it in items]
    labels = np.array([CLASS_TO_IDX[it[1]] for it in items])
    gkeys = np.array([str(get_group_key(it[0], it[1])) for it in items])

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []
    zero_cross_ok = True
    fold_assignments = {}
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(np.zeros(len(paths)), labels, groups=gkeys)):
        # validation partition for C-selection: held-out 20% of the fold's training images,
        # drawn as whole groups (so validation never shares a source leaf with fold-train)
        tr_groups = sorted(set(gkeys[tr_idx]))
        rng = np.random.RandomState(SEED + fold)
        perm = rng.permutation(len(tr_groups))
        n_val_groups = max(1, round(len(tr_groups) * 0.2))
        val_groups = set(np.array(tr_groups)[perm[:n_val_groups]])
        val_mask = np.array([g in val_groups for g in gkeys[tr_idx]])
        val_idx = tr_idx[val_mask]
        fit_idx = tr_idx[~val_mask]

        # zero-crossing assertion: no group appears in both fit and test, and none in both val and test
        fit_groups = set(gkeys[fit_idx]); test_groups = set(gkeys[te_idx]); val_g = set(gkeys[val_idx])
        assert not (fit_groups & test_groups), f"fold {fold}: group crossing fit/test"
        assert not (val_g & test_groups), f"fold {fold}: group crossing val/test"
        fold_assignments[fold] = {'n_fit': len(fit_idx), 'n_val': len(val_idx), 'n_test': len(te_idx),
                                  'n_fit_groups': len(fit_groups), 'n_val_groups': len(val_g), 'n_test_groups': len(test_groups)}
        print(f"Fold {fold}: fit={len(fit_idx)} ({len(fit_groups)} groups) val={len(val_idx)} ({len(val_g)} groups) test={len(te_idx)} ({len(test_groups)} groups)", flush=True)

        stores = load_features()
        idx_map = build_feat_index(stores, 'dfn_clip')
        # DFN probe
        def collect(idxs, ckpt='dfn_clip'):
            X, y = [], []
            for i in idxs:
                img = paths[i]
                where, row = idx_map[img]
                feat = get_feat_row(stores, ckpt, where, row)
                X.append(feat); y.append(labels[i])
            X = np.array(X, dtype=np.float32); y = np.array(y)
            X = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8)
            return X, y
        Xf, yf = collect(fit_idx); Xv, yv = collect(val_idx); Xt, yt = collect(te_idx)
        # C selection on fold validation
        best_C, best_val = 1.0, -1.0
        c_scores = {}
        for C in C_GRID:
            lr = LogisticRegression(C=C, max_iter=2000, solver='lbfgs')
            lr.fit(Xf, yf)
            va = lr.score(Xv, yv)
            c_scores[str(C)] = round(float(va), 4)
            if va > best_val:
                best_val, best_C = va, C
        lr = LogisticRegression(C=best_C, max_iter=2000, solver='lbfgs')
        lr.fit(Xf, yf)
        test_acc = lr.score(Xt, yt)
        c1_lr = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs')
        c1_lr.fit(Xf, yf)
        test_acc_c1 = c1_lr.score(Xt, yt)
        fold_results.append({'fold': fold, 'best_C': best_C, 'test_acc': round(float(test_acc), 4),
                             'test_acc_c1': round(float(test_acc_c1), 4), 'c_val_scores': c_scores,
                             'n_fit': len(fit_idx), 'n_val': len(val_idx), 'n_test': len(te_idx)})
        print(f"  DFN probe: C=1 test={test_acc_c1*100:.1f}%  best-C={best_C} test={test_acc*100:.1f}%", flush=True)

    # ---- summary ----
    accs = [f['test_acc'] for f in fold_results]
    accs_c1 = [f['test_acc_c1'] for f in fold_results]
    summary = {
        'date': '2026-12-05',
        'purpose': 'source-leaf-grouped 5-fold CV with CORRECTED grouping key (class, IMG#)',
        'grouping_key': '(label, IMG_NNNN) from filename; TV prefix excluded; synthetics travel with base photo',
        'n_images': len(items),
        'n_groups': len(groups),
        'n_folds': N_FOLDS,
        'seed': SEED,
        'zero_crossing_assertion': 'passed (no group crosses fit/test or val/test in any fold)',
        'dfn_clip_probe': {
            'per_fold_test_acc': accs,
            'mean_test_acc': round(float(np.mean(accs)), 4),
            'sd_test_acc': round(float(np.std(accs, ddof=1)), 4),
            'per_fold_test_acc_c1': accs_c1,
            'mean_test_acc_c1': round(float(np.mean(accs_c1)), 4),
            'sd_test_acc_c1': round(float(np.std(accs_c1, ddof=1)), 4),
            'folds': fold_results,
        },
        'note': 'LAION-2B probe and fine-tuned ResNet-18 arms run separately (resnet_grouped5fold_20261205.py); LAION val features require extraction.',
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(OUT, 'w') as f:
        json.dump(summary, f, indent=2)
    # manifest: group -> fold assignment (for zero-crossing audit)
    manifest = {'date': '2026-12-05', 'n_groups': len(groups),
                'group_sizes': {str(k): v for k, v in sorted(group_sizes.items())},
                'fold_assignments': {str(k): v for k, v in fold_assignments.items()}}
    with open(MANIFEST_OUT, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSummary: DFN probe mean test acc (best-C) = {np.mean(accs)*100:.1f}% +/- {np.std(accs, ddof=1)*100:.1f}%", flush=True)
    print(f"Summary: DFN probe mean test acc (C=1)  = {np.mean(accs_c1)*100:.1f}% +/- {np.std(accs_c1, ddof=1)*100:.1f}%", flush=True)
    print(f"Saved: {OUT}", flush=True)

if __name__ == '__main__':
    main()
