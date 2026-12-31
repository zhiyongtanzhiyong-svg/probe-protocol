"""Recomputations (CPU).

Addresses analyses computable from archived artifacts:
  A5:  per-C TEST accuracies for the full-data C-scan (C=1 / C=100 / C=300, both CLIP ckpts)
  M3/B1: frozen ResNet-18 probe test values at C=1 and at validation-selected C
         (four-column frozen-probe comparison block)
  M6/A1/B4: zero-shot 11-template UNIFORM ENSEMBLE (pre-specified, no selection)
         per-image predictions + McNemar vs majority predictor + exact binomial
  C3:  per-image McNemar (CLIP vs ResNet representative-seed predictions) at K=1 and full,
         with per-class flip breakdown
  GLM-minor: field 246-image zero-shot per-image predictions (DFN) + McNemar vs majority

Output: results/r9_recompute_20261206.json  (+ data/resnet_frozen_features.npz)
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
import os, sys, json, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import dataset as D
from math import comb

def binom_sf(k, n, p):
    return float(sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1)))

def mcnemar(p1, p2, y):
    b = int(((p1 == y) & (p2 != y)).sum())
    c = int(((p1 != y) & (p2 == y)).sum())
    # exact two-sided McNemar (binomial on discordant pairs)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        lo = min(b, c)
        p = 2 * min(binom_sf(lo, n, 0.5), 1 - binom_sf(lo + 1, n, 0.5))
        p = min(p, 1.0)
    return b, c, p

def main():
    t0 = time.time()
    out = {'date': '2026-12-06', 'purpose': 'Recomputations',
           'device': 'cpu'}

    TPDD = D.TPDDDataset
    train = TPDD('train'); val = TPDD('validation'); test = TPDD('test')
    y_te = np.array([test.name_to_idx[l] for l in test.class_labels])
    y_tr = np.array([train.name_to_idx[l] for l in train.class_labels])
    y_va = np.array([val.name_to_idx[l] for l in val.class_labels])
    cn = list(test.class_names)
    print(f"pool: train={len(train)} val={len(val)} test={len(test)}", flush=True)

    def feats_of(store, which):
        if which == 'train':
            return store['train_feats'] if 'train_feats' in store else store['train']
        return store['test_feats'] if 'test_feats' in store else store['test']

    from sklearn.model_selection import train_test_split
    C_GRID = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
    canon = json.load(open(os.path.join(REPO, 'results', 'canonical_results.json')))

    def cscan(Xtr_full, y_tr_full, Xte, y_te_full):
        # EXACT canonical protocol: 80/20 stratified val (seed 42), fit on 80%,
        # select C on val, refit on 100% train, report per-C TEST accuracy.
        idx_sub, idx_val = train_test_split(np.arange(len(y_tr_full)), test_size=0.2,
                                            random_state=42, stratify=y_tr_full)
        X_tr, y_tr2 = Xtr_full[idx_sub], y_tr_full[idx_sub]
        X_val, y_val = Xtr_full[idx_val], y_tr_full[idx_val]
        scan, val_accs = {}, {}
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=5000, random_state=42)
            clf.fit(X_tr, y_tr2)
            val_accs[str(C)] = round(float((clf.predict(X_val) == y_val).mean()), 4)
            clf_full = LogisticRegression(C=C, max_iter=5000, random_state=42)
            clf_full.fit(Xtr_full, y_tr_full)
            scan[str(C)] = {'val_acc': val_accs[str(C)],
                            'test_acc': round(float((clf_full.predict(Xte) == y_te_full).mean()), 4)}
        best_C = max(val_accs, key=val_accs.get)
        return best_C, scan

    # ---------- 1. CLIP C-scan: val selection + per-C TEST ----------
    out['clip_cscan_test'] = {}
    for ck, f in (('dfn_clip', 'canonical_clip_features_dfn.npz'),
                  ('laion2b', 'clip_features_laion_clean.npz')):
        store = np.load(os.path.join(REPO, 'data', f), allow_pickle=True)
        Xtr = feats_of(store, 'train'); Xte = feats_of(store, 'test')
        y_tr_c = np.asarray(store['train_y'] if 'train_y' in store else store['train_labels'], dtype=int)
        y_te_c = np.asarray(store['test_y'] if 'test_y' in store else store['test_labels'], dtype=int)
        best_C, scan = cscan(Xtr, y_tr_c, Xte, y_te_c)
        rep = None
        if ck == 'dfn_clip' and 'val_accs' in canon:
            rep = all(abs(scan[c]['val_acc'] - canon['val_accs'][c]) < 0.001 for c in canon['val_accs'])
        out['clip_cscan_test'][ck] = {'best_C_val_selected': best_C, 'scan': scan,
                                      'val_repl_matches_canonical': rep,
                                      'report': {str(k): scan[str(k)]['test_acc'] for k in (1.0, 100.0, 300.0)}}
        print(f"{ck}: best_C={best_C} repl={rep} test(C=1)={scan['1.0']['test_acc']} "
              f"test(C=100)={scan['100.0']['test_acc']} test(C=300)={scan['300.0']['test_acc']}", flush=True)

    # ---------- 2. Frozen ResNet-18 probe (archived canonical values; no re-extraction) ----------
    rn = canon['matrix'].get('resnet_frozen_bestC', {})
    rn1 = canon['matrix'].get('resnet_frozen_linear', {})
    out['resnet_frozen_test'] = {
        'source': 'results/canonical_results.json matrix (archived canonical run)',
        'best_C_val_selected': canon.get('resnet_frozen_best_C'),
        'C1_test_acc': rn1.get('accuracy'), 'C1_bal_acc': rn1.get('balanced_accuracy'),
        'bestC_test_acc': rn.get('accuracy'), 'bestC_bal_acc': rn.get('balanced_accuracy')}
    print("resnet frozen (archived): C1 test =", rn1.get('accuracy'),
          " best-C test =", rn.get('accuracy'), "best_C =", canon.get('resnet_frozen_best_C'), flush=True)

    # ---------- 3. Zero-shot ensemble + McNemar (both checkpoints) ----------
    import open_clip
    EN_NAME = json.load(open(os.path.join(REPO, 'results', 'zero_shot_fixed_20261204.json')))['EN_NAME_mapping']
    def make_prompt(tname, name):
        en = EN_NAME.get(name, name.replace('_', ' '))
        if name == 'healthy':
            return {'EN-Label': en, 'EN-Photo': 'a photo of a healthy tobacco leaf',
                    'EN-Symptom': 'a healthy tobacco leaf with no visible symptoms',
                    'EN-Closeup': 'a close-up photo of a healthy tobacco plant',
                    'EN-Disease': 'a healthy tobacco leaf with no disease',
                    'EN-Expert': 'tobacco plant pathology: healthy leaf, no disease present'}[tname]
        return {'EN-Label': en,
                'EN-Photo': f'a photo of a tobacco leaf with {en}',
                'EN-Symptom': f'tobacco leaf showing symptoms of {en}',
                'EN-Closeup': f'a close-up photo of {en} on a tobacco plant',
                'EN-Disease': f'{en} on a tobacco leaf',
                'EN-Expert': f'tobacco plant pathology: {en} identification'}[tname]
    TEMPLATES = ["EN-Label", "CN-Label", "EN-Photo", "CN-Photo",
                 "EN-Symptom", "CN-Symptom", "EN-Closeup", "CN-Closeup",
                 "EN-Disease", "CN-Disease", "EN-Expert"]
    CKPTS = {'dfn_clip': 'checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin',
             'laion2b': 'checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin'}
    maj_class = int(np.bincount(y_te).argmax())
    maj_pred = np.full(len(y_te), maj_class)
    import zero_shot_fixed_20261204 as ZS
    TEMPLATES, make_prompt = ZS.TEMPLATES, ZS.make_prompt
    out['zero_shot_ensemble'] = {}
    for ck, path in CKPTS.items():
        store = np.load(os.path.join(REPO, 'data',
                                     'canonical_clip_features_dfn.npz' if ck == 'dfn_clip'
                                     else 'clip_features_laion_clean.npz'), allow_pickle=True)
        Xte = feats_of(store, 'test')
        model, _, _ = open_clip.create_model_and_transforms('ViT-L-14', pretrained=os.path.join(REPO, path))
        model.eval()
        tok = open_clip.get_tokenizer('ViT-L-14')
        S = []
        with torch.no_grad():
            for tname in TEMPLATES:
                prompts = [make_prompt(tname, n) for n in cn]
                t = model.encode_text(tok(prompts))
                t = t / t.norm(dim=-1, keepdim=True)
                S.append((t @ torch.from_numpy(Xte).T).numpy())
        del model
        S = np.stack(S)  # [11, 16, 138]
        ens = S.mean(axis=0).argmax(axis=0)
        per_tmpl = [S[ti].argmax(axis=0) for ti in range(len(TEMPLATES))]
        b, c, p = mcnemar(ens, maj_pred, y_te)
        kb = int((ens == y_te).mean() * len(y_te))
        out['zero_shot_ensemble'][ck] = {
            'ensemble_acc_pct': round(float((ens == y_te).mean()) * 100, 2),
            'mcnemar_vs_majority': {'b': b, 'c': c, 'exact_p_two_sided': round(p, 4)},
            'exact_binomial_vs_baseline_pct': {'n_correct': kb,
                'p_one_sided_vs_13.04pct': round(binom_sf(kb, len(y_te), 0.1304), 6)},
            'per_image_preds': ens.tolist(),
        }
        print(f"{ck}: ensemble={kb}/138={kb/138*100:.2f}%  mcnemar b/c={b}/{c} p={p:.4f}", flush=True)

    # ---------- 4. Per-image McNemar K=1 / full (archived representative-seed preds) ----------
    out['per_image_mcnemar'] = {}
    for regime in ('k1', 'full'):
        pc = np.load(os.path.join(REPO, f'data/p2_clip_{regime}_preds.npy'))
        pr = np.load(os.path.join(REPO, f'data/p2_resnet_{regime}_preds.npy'))
        b, c, p = mcnemar(pc, pr, y_te)
        flips = {}
        disc = (pc != pr)
        for ci, cname in enumerate(cn):
            f = int((disc & (y_te == ci)).sum())
            if f:
                flips[cname] = f
        acc_c = float((pc == y_te).mean()); acc_r = float((pr == y_te).mean())
        out['per_image_mcnemar'][regime] = {
            'clip_acc_pct': round(acc_c * 100, 2), 'resnet_acc_pct': round(acc_r * 100, 2),
            'clip_minus_resnet_pp': round((acc_c - acc_r) * 100, 2),
            'mcnemar': {'b_clip_only': b, 'c_resnet_only': c, 'exact_p_two_sided': round(p, 4),
                        'discordant_pairs': b + c, 'discordant_by_class': flips}}
        print(f"{regime}: clip={acc_c*100:.1f} resnet={acc_r*100:.1f} b/c={b}/{c} p={p:.4f} flips={flips}", flush=True)

    # ---------- 5. Field 246 zero-shot (DFN) per-image + McNemar ----------
    try:
        entries = json.load(open(os.path.join(REPO, 'data', 'field', 'labels.json')))
        ds = D.FieldDataset(os.path.join(REPO, 'data', 'field')) if hasattr(D, 'FieldDataset') else None
        if ds is None:
            from PIL import Image
            from torchvision import transforms as TF
            tfm = TF.Compose([TF.Resize(224), TF.CenterCrop(224),
                              TF.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
            labels = [e['label'] for e in entries]
            cls = sorted(set(labels))
            l2i = {c: i for i, c in enumerate(cls)}
            ys = np.array([l2i[l] for l in labels])
            model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14',
                              pretrained=os.path.join(REPO, CKPTS['dfn_clip']))
            model.eval()
            from field_eval import ZH_EN
            preds = []
            with torch.no_grad():
                for i in range(0, len(entries), 8):
                    pr = []
                    for j in range(i, min(i + 8, len(entries))):
                        e = entries[j]
                        img = Image.open(os.path.join(REPO, 'data', 'field', e['image'])).convert('RGB')
                        x = model.encode_image(preprocess(img))
                        en = ZH_EN.get(e['label'], e['label'])
                        prompt = ('a photo of a healthy tobacco leaf' if e['label'] == 'healthy'
                                  else f'a photo of a tobacco leaf with {en}')
                        tt = model.encode_text(tok([prompt]))
                        tt = tt / tt.norm(dim=-1, keepdim=True)
                        sim = (x / x.norm(dim=-1, keepdim=True) @ tt.T)
                        pr.append(int(sim.argmax()))
                    preds.extend(pr)
            preds = np.array(preds)
            maj_f = int(np.bincount(ys).argmax())
            b, c, p = mcnemar(preds, np.full(len(ys), maj_f), ys)
            out['field_zeroshot_mcnemar'] = {
                'n': len(ys), 'dfn_acc_pct': round(float((preds == ys).mean()) * 100, 1),
                'majority_pct': round(float((np.full(len(ys), maj_f) == ys).mean()) * 100, 1),
                'mcnemar_vs_majority': {'b': b, 'c': c, 'exact_p_two_sided': round(p, 4)},
                'per_image_preds': preds.tolist()}
            print("field: done", flush=True)
    except Exception as e:
        out['field_zeroshot_mcnemar'] = {'error': repr(e)}
        print('field step error:', repr(e), flush=True)

    out['elapsed_s'] = round(time.time() - t0, 1)
    with open(os.path.join(REPO, 'results', 'r9_recompute_20261206.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    print("SAVED", os.path.join(REPO, 'results', 'r9_recompute_20261206.json'), flush=True)

if __name__ == '__main__':
    main()
