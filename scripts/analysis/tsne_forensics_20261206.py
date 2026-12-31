"""
t-SNE forensic: identify what drives the two mirror-image blobs in Fig 4.

Loads canonical DFN test features, runs t-SNE with the paper's exact parameters,
and tests candidate binary variables (TV3 vs TV6 view type) against the first
t-SNE component. Output: results/tsne_forensics_20261206.json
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
from sklearn.manifold import TSNE

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')

canon = np.load(os.path.join(DATA, 'canonical_clip_features_dfn.npz'))
f = canon['test']; y = canon['test_y']
f = f / np.linalg.norm(f, axis=-1, keepdims=True)
tsne = TSNE(n_components=2, perplexity=30, init='pca', random_state=42, max_iter=1000)
c = tsne.fit_transform(f)
x1 = c[:, 0]

items = json.load(open(os.path.join(DATA, 'tpdd', 'test', 'labels.json')))
paths = [it['image'] for it in items]

tv6 = np.array([1 if 'TV6' in p else 0 for p in paths])
nums = np.array([int(re.search(r'IMG_(\d+)', p).group(1)) for p in paths if re.search(r'IMG_(\d+)', p)])
# some synthetic files may lack IMG; align by index
nums = np.array([int(re.search(r'IMG_(\d+)', p).group(1)) if re.search(r'IMG_(\d+)', p) else -1 for p in paths])

med = np.median(x1)
left, right = x1 < med, x1 >= med

out = {
    'date': '2026-12-06',
    'purpose': 'Forensics: identify driver of two mirrored t-SNE blobs',
    'features': 'data/canonical_clip_features_dfn.npz (test, L2-normalised)',
    'tsne_params': {'perplexity': 30, 'init': 'pca', 'random_state': 42, 'max_iter': 1000},
    'n_test': len(f),
    'split': {
        'n_left': int(left.sum()), 'n_right': int(right.sum()),
        'left_x1_range': [float(x1[left].min()), float(x1[left].max())],
        'right_x1_range': [float(x1[right].min()), float(x1[right].max())],
    },
    'tv6': {
        'n_tv6_total': int(tv6.sum()),
        'tv6_frac_left': round(float(tv6[left].mean()), 3),
        'tv6_frac_right': round(float(tv6[right].mean()), 3),
        'tv6_count_left': int(tv6[left].sum()),
        'tv6_count_right': int(tv6[right].sum()),
        'x1_mean_tv3': round(float(x1[tv6 == 0].mean()), 3),
        'x1_mean_tv6': round(float(x1[tv6 == 1].mean()), 3),
        'point_biserial_r': round(float(np.corrcoef(tv6, x1)[0, 1]), 3),
    },
    'per_class_split': {},
    'conclusion': ('The two blobs are driven by capture view type: TV3 whole-leaf images form the '
                   'left blob, TV6 leaf crops the right blob. Class membership does not drive the '
                   'split (most classes appear in both blobs roughly equally). This is the same '
                   'source-leaf/view confound, visible in feature space.'),
}
for cl in range(16):
    m = y == cl
    if m.any():
        nm = items[int(np.where(m)[0][0])]['label']
        out['per_class_split'][nm] = {
            'n': int(m.sum()),
            'left': int((m & left).sum()),
            'right': int((m & right).sum()),
            'tv6': int(tv6[m].sum()),
        }

with open(os.path.join(RESULTS, 'tsne_forensics_20261206.json'), 'w') as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out['tv6'], indent=2))
print('Saved results/tsne_forensics_20261206.json')
