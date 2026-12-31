"""
Grouped split re-run.
Creates a source-leaf-grouped split and re-fits probes.
Group key: IMG_NNNN base photo ID (before __on__ / _aug suffixes).
Target: 651 train / 71 val / 71 test (matching rebuilt manifest counts).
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
import os, json, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'grouped_split_results_20261202.json')

CLASSES = [
    'anthracnose', 'black_shank', 'brown_spot', 'cmv', 'frog_eye',
    'genetic_abnormality', 'healthy', 'nematodes', 'potato_tuber_moth',
    'pvy', 'sunscald', 'target_spot', 'tmv', 'tswv', 'weather_fleck', 'wildfire'
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

def get_group_key(image_path):
    """Extract base photo ID: IMG_NNNN (before __on__, _aug, etc.)"""
    basename = os.path.basename(image_path)
    # Remove extension
    name = os.path.splitext(basename)[0]
    # Find IMG_NNNN pattern
    m = re.search(r'IMG_(\d+)', name)
    if m:
        # Also include the TV prefix for sub-classification
        tv_m = re.match(r'(TV\d+_\d+)_IMG_\d+', name)
        if tv_m:
            return f'{tv_m.group(1)}_IMG_{m.group(1)}'
        return f'IMG_{m.group(1)}'
    return name  # fallback: use full name

def main():
    # Load all images from current splits
    all_images = []  # (relative_path, label, original_split)
    for split in ['train', 'test', 'validation']:
        with open(os.path.join(DATA, 'tpdd', split, 'labels.json')) as f:
            items = json.load(f)
        for item in items:
            all_images.append((item['image'], item['label'], split))
    
    print(f"Total images: {len(all_images)}")
    
    # Assign groups
    img_to_group = {}
    for img, label, split in all_images:
        g = get_group_key(img)
        img_to_group[img] = g
    
    groups = defaultdict(list)
    for img, label, split in all_images:
        g = get_group_key(img)
        groups[g].append((img, label))
    
    print(f"Total groups: {len(groups)}")
    
    # Stratified group split: 71 test groups, 71 val groups, rest train
    # Assign groups to classes (majority class in group)
    group_class = {}
    group_size = {}
    for g, members in groups.items():
        labels = [m[1] for m in members]
        # Majority class
        from collections import Counter
        mc = Counter(labels).most_common(1)[0][0]
        group_class[g] = mc
        group_size[g] = len(members)
    
    # Group by class
    class_groups = defaultdict(list)
    for g, cls in group_class.items():
        class_groups[cls].append(g)
    
    # Stratified selection: pick ~71 test groups, ~71 val groups
    # Proportional to class size
    n_test_groups = 71
    n_val_groups = 71
    
    test_groups = set()
    val_groups = set()
    
    # For each class, proportionally assign groups to test/val
    total_groups = len(groups)
    for cls, glist in sorted(class_groups.items()):
        n_cls = len(glist)
        # Proportional allocation
        n_test_cls = max(1, round(n_cls * n_test_groups / total_groups)) if n_cls > 2 else (1 if n_cls == 1 else 0)
        n_val_cls = max(1, round(n_cls * n_val_groups / total_groups)) if n_cls > 2 else (0 if n_cls == 1 else 1)
        # Don't exceed available
        n_test_cls = min(n_test_cls, n_cls - 1) if n_cls > 1 else 0
        n_val_cls = min(n_val_cls, n_cls - n_test_cls - 1) if n_cls > n_test_cls + 1 else 0
        
        # Shuffle deterministically
        np.random.seed(42)
        shuffled = list(glist)
        np.random.shuffle(shuffled)
        
        for g in shuffled[:n_test_cls]:
            test_groups.add(g)
        for g in shuffled[n_test_cls:n_test_cls + n_val_cls]:
            val_groups.add(g)
    
    # Assign images to splits
    train_imgs = []
    val_imgs = []
    test_imgs = []
    
    for img, label, orig_split in all_images:
        g = get_group_key(img)
        if g in test_groups:
            test_imgs.append((img, label))
        elif g in val_groups:
            val_imgs.append((img, label))
        else:
            train_imgs.append((img, label))
    
    print(f"\nGrouped split: train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")
    print(f"Test groups: {len(test_groups)}, Val groups: {len(val_groups)}")
    
    # Check class balance in test
    test_classes = [l for _, l in test_imgs]
    from collections import Counter
    tc = Counter(test_classes)
    print(f"Test class dist: {dict(sorted(tc.items(), key=lambda x: -x[1]))}")
    
    # Load features (DNF canonical)
    d = np.load(os.path.join(DATA, 'canonical_clip_features_dfn.npz'), allow_pickle=True)
    
    # Build image -> feature index mapping
    # Current order: train (1295) indexed 0-1294, test (138) indexed 1295-1432
    feat_index = {}
    idx = 0
    with open(os.path.join(DATA, 'tpdd', 'train', 'labels.json')) as f:
        for item in json.load(f):
            feat_index[item['image']] = idx
            idx += 1
    with open(os.path.join(DATA, 'tpdd', 'test', 'labels.json')) as f:
        for item in json.load(f):
            feat_index[item['image']] = idx
            idx += 1
    TRAIN_N = 1295
    
    # Also need validation features
    val_feat_file = os.path.join(DATA, 'val_features_dfn.npz')
    if os.path.exists(val_feat_file):
        vd = np.load(val_feat_file, allow_pickle=True)
        val_feats_all = vd['features']
        val_labels_all = vd['labels']
        with open(os.path.join(DATA, 'tpdd', 'validation', 'labels.json')) as f:
            val_items = json.load(f)
        for i, item in enumerate(val_items):
            feat_index[item['image']] = f'val_{i}'
    else:
        val_feats_all = None
    
    def get_feat(img):
        if img not in feat_index:
            return None
        v = feat_index[img]
        if isinstance(v, str) and v.startswith('val_'):
            vi = int(v[4:])
            if val_feats_all is not None and vi < len(val_feats_all):
                return val_feats_all[vi]
            return None
        if v < TRAIN_N:
            return d['train'][v]
        else:
            ti = v - TRAIN_N
            if ti < d['test'].shape[0]:
                return d['test'][ti]
            return None
    
    # Build feature arrays for new split
    train_feats = []
    train_labels = []
    for img, label in train_imgs:
        feat = get_feat(img)
        if feat is not None:
            train_feats.append(feat)
            train_labels.append(CLASS_TO_IDX[label])
    
    test_feats = []
    test_labels = []
    for img, label in test_imgs:
        feat = get_feat(img)
        if feat is not None:
            test_feats.append(feat)
            test_labels.append(CLASS_TO_IDX[label])
    
    val_feats_list = []
    val_labels_list = []
    for img, label in val_imgs:
        feat = get_feat(img)
        if feat is not None:
            val_feats_list.append(feat)
            val_labels_list.append(CLASS_TO_IDX[label])
    
    train_feats = np.array(train_feats, dtype=np.float32)
    test_feats = np.array(test_feats, dtype=np.float32)
    train_labels = np.array(train_labels, dtype=int)
    test_labels = np.array(test_labels, dtype=int)
    val_feats = np.array(val_feats_list, dtype=np.float32) if val_feats_list else None
    val_labels = np.array(val_labels_list, dtype=int) if val_labels_list else None
    
    print(f"\nFeature mapping: train={len(train_feats)}, val={0 if val_feats is None else len(val_feats)}, test={len(test_feats)}")
    
    if len(test_feats) < 10:
        print("ERROR: Not enough test features mapped. Aborting.")
        results = {'error': 'Insufficient feature mapping', 'train': len(train_feats), 'test': len(test_feats)}
        with open(OUT, 'w') as f:
            json.dump(results, f, indent=2)
        return
    
    # L2 normalize
    train_feats = train_feats / (np.linalg.norm(train_feats, axis=-1, keepdims=True) + 1e-8)
    test_feats = test_feats / (np.linalg.norm(test_feats, axis=-1, keepdims=True) + 1e-8)
    if val_feats is not None:
        val_feats = val_feats / (np.linalg.norm(val_feats, axis=-1, keepdims=True) + 1e-8)
    
    # Fit probe: C=1 (default) and C-selected
    C_GRID = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    
    # C=1 probe
    lr1 = LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', multi_class='multinomial')
    lr1.fit(train_feats, train_labels)
    acc_c1 = lr1.score(test_feats, test_labels)
    
    # C-selected (best on validation)
    best_C = 1.0
    best_val_acc = 0.0
    c_scores = {}
    if val_feats is not None and len(val_feats) > 0:
        for C in C_GRID:
            lr = LogisticRegression(C=C, max_iter=1000, solver='lbfgs', multi_class='multinomial')
            lr.fit(train_feats, train_labels)
            va = lr.score(val_feats, val_labels)
            c_scores[C] = round(float(va), 4)
            if va > best_val_acc:
                best_val_acc = va
                best_C = C
        # Refit with best C
        lr_best = LogisticRegression(C=best_C, max_iter=1000, solver='lbfgs', multi_class='multinomial')
        lr_best.fit(train_feats, train_labels)
        acc_best = lr_best.score(test_feats, test_labels)
    else:
        best_C = 1.0
        acc_best = acc_c1
        c_scores = {}
    
    # ResNet reference (from current split results)
    # We can't easily retrain ResNet here, so report the existing number as reference
    resnet_ref = 0.877  # from current held-out
    
    results = {
        'date': '2026-12-02',
        'purpose': 'Grouped split probe re-run',
        'split': {
            'train': int(len(train_feats)),
            'val': int(0 if val_feats is None else len(val_feats)),
            'test': int(len(test_feats)),
            'n_test_groups': len(test_groups),
            'n_val_groups': len(val_groups),
        },
        'dfn_clip_probe': {
            'C1_acc': round(float(acc_c1), 4),
            'best_C': float(best_C),
            'best_C_acc': round(float(acc_best), 4),
            'C_scores': {str(k): v for k, v in c_scores.items()},
        },
        'resnet_reference_current_split': resnet_ref,
        'note': 'ResNet not retrained on grouped split (requires GPU); probe-only comparison',
    }
    
    print(f"\n=== Results (DNF-CLIP probe, grouped split) ===")
    print(f"  C=1:      {acc_c1*100:.1f}%")
    print(f"  Best C={best_C}: {acc_best*100:.1f}%")
    print(f"  C-scores: {c_scores}")
    print(f"  ResNet (current split ref): {resnet_ref*100:.1f}%")
    
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT}")

if __name__ == '__main__':
    main()
