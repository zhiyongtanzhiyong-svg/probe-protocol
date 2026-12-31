"""Synthetic-file provenance reconciliation.

Question: S1 says augmented/paste files travel with the base photograph under the
(class, IMG-number) group key; Limitation 7 says 173 synthetic files form singleton
groups. This script reproduces the EXACT grouping + fold logic of
scripts/analysis/grouped5fold_probe_20261205.py (CPU only, no training) and reports:
  - how many of the 99 augmented and 74 paste files match a real parent group,
  - how many form synthetic-only (singleton) groups,
  - for pastes: host/donor IMG presence (host-keyed vs donor-keyed),
  - how many enter the image-level validation/test splits (expected: none),
  - how many land on a fold's validation or test side under the grouped 5-fold.

Faithfulness checks: group count must equal the archived manifest (782) and the
per-fold n_fit/n_val/n_test must match data/grouped5fold_manifest_20261205.json.

Output: results/synthetic_provenance_reconciliation_20261227.json
"""
import json
import os
import re
import sys
from collections import defaultdict, Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'synthetic_provenance_reconciliation_20261227.json')

CLASSES = ['anthracnose', 'black_shank', 'brown_spot', 'cmv', 'frog_eye', 'genetic_abnormality',
           'healthy', 'nematodes', 'potato_tuber_moth', 'pvy', 'sunscald', 'target_spot',
           'tmv', 'tswv', 'weather_fleck', 'wildfire']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
N_FOLDS = 5
SEED = 42


def get_group_key(image_path, label):
    """EXACT copy of grouped5fold_probe_20261205.py get_group_key."""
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


def is_synth(name):
    return ('_aug' in name) or ('__on__' in name)


def main():
    items = load_all()
    print(f"Total images: {len(items)}", flush=True)

    groups = defaultdict(list)
    for img, label, split in items:
        groups[get_group_key(img, label)].append((img, label, split))
    n_groups = len(groups)
    print(f"Groups under corrected key: {n_groups}", flush=True)

    paths = [it[0] for it in items]
    labels = np.array([CLASS_TO_IDX[it[1]] for it in items])
    gkeys = np.array([str(get_group_key(it[0], it[1])) for it in items])

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    # 2026-12-29 FIX: record each image's role in EVERY fold.
    # The previous single-entry dict was overwritten by later folds (StratifiedGroupKFold
    # places each image on the training side in 4 of 5 folds), so every record ended up
    # stamped with fold 4's role; "in_grouped_val_or_test_any_fold=66" was therefore a
    # fold-4-local count (32 val + 34 test), not a five-fold aggregate.
    fold_sides = defaultdict(dict)  # index -> {fold: 'fit'|'val'|'test'}
    fold_counts = {}
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(np.zeros(len(paths)), labels, groups=gkeys)):
        tr_groups = sorted(set(gkeys[tr_idx]))
        rng = np.random.RandomState(SEED + fold)
        perm = rng.permutation(len(tr_groups))
        n_val_groups = max(1, round(len(tr_groups) * 0.2))
        val_groups = set(np.array(tr_groups)[perm[:n_val_groups]])
        val_mask = np.array([g in val_groups for g in gkeys[tr_idx]])
        fit_idx = tr_idx[~val_mask]
        val_idx = tr_idx[val_mask]
        for i in fit_idx:
            fold_sides[int(i)][fold] = 'fit'
        for i in val_idx:
            fold_sides[int(i)][fold] = 'val'
        for i in te_idx:
            fold_sides[int(i)][fold] = 'test'
        fold_counts[fold] = {'n_fit': int(len(fit_idx)), 'n_val': int(len(val_idx)),
                             'n_test': int(len(te_idx))}

    # ---- faithfulness check against the archived manifest ----
    manifest = json.load(open(os.path.join(DATA, 'grouped5fold_manifest_20261205.json')))
    assert n_groups == manifest['n_groups'], f"group count {n_groups} != manifest {manifest['n_groups']}"
    for fold, cnt in fold_counts.items():
        m = manifest['fold_assignments'][str(fold)]
        for k in ('n_fit', 'n_val', 'n_test'):
            assert cnt[k] == m[k], f"fold {fold} {k}: {cnt[k]} != manifest {m[k]}"
    print("Faithfulness check PASSED (groups + per-fold counts match archived manifest).", flush=True)

    # ---- synthetic-file reconciliation ----
    synth_idx = [i for i, (img, label, split) in enumerate(items) if is_synth(os.path.basename(img))]
    n_aug = sum(1 for i in synth_idx if '_aug' in os.path.basename(items[i][0]))
    n_paste = sum(1 for i in synth_idx if '__on__' in os.path.basename(items[i][0]))

    group_members = defaultdict(list)
    for i, (img, label, split) in enumerate(items):
        group_members[get_group_key(img, label)].append(i)

    per_file = []
    stats = Counter()
    for i in synth_idx:
        img, label, split = items[i]
        name = os.path.basename(img)
        gk = get_group_key(img, label)
        members = group_members[gk]
        real_members = [j for j in members if not is_synth(os.path.basename(items[j][0]))]
        matched = len(real_members) > 0
        # type & keying
        if '__on__' in name:
            ftype = 'paste'
            m_host = re.search(r'(TV\d+_\d+(?:_IMG_\d+)?)__on__', name)
            host_has_img = bool(re.search(r'IMG_(\d+)__on__', name))
            m_donor = re.search(r'__on__TV\d+_\d+_IMG_(\d+)_paste', name)
            donor_img = m_donor.group(1) if m_donor else None
            # host IMG presence in same class dir (real files only)
            host_img = re.search(r'IMG_(\d+)__on__', name)
            host_img = host_img.group(1) if host_img else None
            keying = 'host_img' if host_has_img else 'donor_img(tv-only host)'
        else:
            ftype = 'aug'
            m_base = re.search(r'IMG_(\d+)_aug', name)
            keying = 'base_img' if m_base else 'no_img(fallback singleton key)'
        sides_i = fold_sides[i]
        test_folds = sorted(f for f, s in sides_i.items() if s == 'test')
        val_folds = sorted(f for f, s in sides_i.items() if s == 'val')
        fit_folds = sorted(f for f, s in sides_i.items() if s == 'fit')
        assert len(test_folds) == 1, f"{name}: {len(test_folds)} test-side folds"
        rec = {
            'file': f"{label}/{name}", 'split': split, 'type': ftype, 'keying': keying,
            'group_key': f"{gk[0]}|{gk[1]}",
            'group_size': len(members), 'n_real_in_group': len(real_members),
            'matched_to_real_parent': matched,
            'grouped_test_fold': test_folds[0],
            'grouped_val_folds': val_folds,
            'grouped_fit_folds': fit_folds,
        }
        per_file.append(rec)
        stats[(ftype, 'total')] += 1
        stats[(ftype, 'matched' if matched else 'synth_only')] += 1
        stats[(ftype, keying)] += 1
        if split in ('validation', 'test'):
            stats[(ftype, f'image_level_{split}')] += 1

    synth_side_per_fold = {f: Counter() for f in range(N_FOLDS)}
    for i in synth_idx:
        for f, s in fold_sides[i].items():
            synth_side_per_fold[f][s] += 1

    # Cross-set candidate pairs: augmented files WITHOUT
    # a standard IMG_ number get a fallback singleton group key (full filename stem), so an
    # augmented view and its real original can land on different sides of the same fold.
    # A fold counts when one is on the test side and the other on the fit/val side (either
    # direction). Paste composites are excluded by construction: their group keys carry the
    # host/donor IMG number and travel with that group.
    real_by_stem = {}
    for j, (img_j, label_j, _sp) in enumerate(items):
        if not is_synth(os.path.basename(img_j)):
            real_by_stem[(label_j, os.path.splitext(os.path.basename(img_j))[0])] = j
    pairs_per_fold = Counter()
    pair_dir = Counter()
    pair_files = []
    for i in synth_idx:
        img, label, _split = items[i]
        name = os.path.basename(img)
        stem = os.path.splitext(name)[0]
        if '_aug' not in name or re.search(r'IMG_\d+', stem):
            continue
        m = re.match(r'(.+)_aug\d*$', stem)
        if not m:
            continue
        j = real_by_stem.get((label, m.group(1)))
        if j is None:
            continue
        for f in range(N_FOLDS):
            si, sj = fold_sides[i][f], fold_sides[j][f]
            if (si == 'test') != (sj == 'test'):
                pairs_per_fold[f] += 1
                pair_dir['aug_in_test_parent_in_fitval' if si == 'test'
                        else 'aug_in_fitval_parent_in_test'] += 1
                pair_files.append({'aug': name, 'parent': os.path.basename(items[j][0]),
                                   'fold': f, 'aug_side': si, 'parent_side': sj})

    out = {
        'date': '2026-12-27',
        'corrected': '2026-12-29',
        'correction_note': 'Fold-role recording fixed: the '
                           '2026-12-27 run stamped every synthetic file with fold 4\'s role (a '
                           'single-entry dict overwritten across folds), so the old field '
                           'in_grouped_val_or_test_any_fold=66 was fold-4-local (32 val + 34 '
                           'test), not a five-fold aggregate. Replaced by per-fold roles in '
                           'per_file, per-fold synthetic side counts, and cross-set candidate-'
                           'pair counts. Grouping logic, seed, and manifest fidelity '
                           'assertions are unchanged.',
        'purpose': 'Synthetic-file provenance reconciliation: '
                   'actual match results under the (class, IMG-number) group key, vs the design '
                   'claim that synthetics travel with the base photograph.',
        'script': 'scripts/analysis/synthetic_provenance_reconciliation_20261227.py',
        'grouping_logic': 'EXACT copy of grouped5fold_probe_20261205.py get_group_key + '
                          'StratifiedGroupKFold(5, shuffle=True, random_state=42) + per-fold '
                          '20% validation groups (RandomState(42+fold)); faithfulness verified '
                          'against data/grouped5fold_manifest_20261205.json (782 groups; per-fold '
                          'n_fit/n_val/n_test all match).',
        'totals': {'n_images': len(items), 'n_groups': n_groups,
                   'n_synthetics': len(synth_idx), 'n_aug': n_aug, 'n_paste': n_paste},
        'by_type': {f"{k[0]}|{k[1]}": v for k, v in sorted(stats.items())},
        'summary': {
            'aug_total': n_aug, 'paste_total': n_paste,
            'aug_matched_to_real_parent': stats[('aug', 'matched')],
            'aug_synth_only_group': stats[('aug', 'synth_only')],
            'paste_matched_to_real_parent': stats[('paste', 'matched')],
            'paste_synth_only_group': stats[('paste', 'synth_only')],
            'paste_keyed_to_host_img': stats[('paste', 'host_img')],
            'paste_keyed_to_donor_img_tv_only_host': stats[('paste', 'donor_img(tv-only host)')],
            'in_image_level_validation_or_test': stats[('aug', 'image_level_validation')]
                + stats[('aug', 'image_level_test')] + stats[('paste', 'image_level_validation')]
                + stats[('paste', 'image_level_test')],
            'grouped_synth_on_test_side_any_fold': sum(
                1 for i in synth_idx if any(s == 'test' for s in fold_sides[i].values())),
            'grouped_synth_on_val_side_any_fold': sum(
                1 for i in synth_idx if any(s == 'val' for s in fold_sides[i].values())),
            'grouped_synth_val_or_test_fold_appearances': sum(
                1 for i in synth_idx for s in fold_sides[i].values() if s in ('val', 'test')),
            'synth_side_per_fold': {str(f): dict(synth_side_per_fold[f]) for f in range(N_FOLDS)},
            'fold4_local_val_or_test': synth_side_per_fold[4]['val'] + synth_side_per_fold[4]['test'],
            'cross_set_candidate_pairs_per_fold': {str(f): pairs_per_fold.get(f, 0) for f in range(N_FOLDS)},
            'cross_set_candidate_pairs_total': sum(pairs_per_fold.values()),
            'cross_set_candidate_pair_directions': dict(pair_dir),
        },
        'per_file': per_file,
        'cross_set_candidate_pair_files': pair_files,
    }
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out['summary'], indent=1))
    print(f"Wrote {OUT}")


if __name__ == '__main__':
    main()
