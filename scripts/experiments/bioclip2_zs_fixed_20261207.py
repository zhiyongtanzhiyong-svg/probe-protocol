"""BioCLIP 2 zero-shot under the CORRECTED 11-template protocol (protocol-matched rerun).
The archived 10.1% (KG-Combined) was under the superseded 14-template protocol.
Also reports per-class recall + balanced accuracy (singleton issue) and McNemar vs majority.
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
import numpy as np, torch
from math import comb

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
import dataset as D
import zero_shot_fixed_20261204 as ZS

def binom_sf(k, n, p):
    return float(sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1)))

def main():
    t0 = time.time()
    ds = D.TPDDDataset('test')
    cn = ds.class_names
    y = np.array([ds.name_to_idx[l] for l in ds.class_labels])
    n = len(ds)
    assert n == 138
    maj = int(np.bincount(y).argmax())
    maj_pred = np.full(n, maj)

    import open_clip
    path = os.path.join(REPO, 'checkpoints/bioclip2/open_clip_pytorch_model.bin')
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-L-14', pretrained=path)
    model.eval()
    tok = open_clip.get_tokenizer('ViT-L-14')

    # images: canonical protocol = uint8 -> open_clip preprocess
    feats = []
    with torch.no_grad():
        for i in range(0, n, 16):
            batch = [preprocess(ZS.tensor_to_pil(ds[j]['image'])) for j in range(i, min(i + 16, n))]
            f = model.encode_image(torch.stack(batch))
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float64))
            print(f"img {min(i+16, n)}/{n}", end=' \r', flush=True)
    F = np.vstack(feats)
    print()

    S = []
    per = {}
    for tname in ZS.TEMPLATES:
        prompts = [ZS.make_prompt(tname, name) for name in cn]
        with torch.no_grad():
            t = model.encode_text(tok(prompts))
            t = (t / t.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float64)
        sim = t @ F.T
        S.append(sim)
        pred = sim.argmax(axis=0)
        per[tname] = {'acc_pct': round(float((pred == y).mean()) * 100, 2),
                      'n_correct': int((pred == y).sum())}
    S = np.stack(S)  # [11, 16, 138]
    bname = max(per, key=lambda k: per[k]['acc_pct'])
    bpred = S[[i for i, t in enumerate(ZS.TEMPLATES) if t == bname][0]].argmax(axis=0)
    ens = S.mean(axis=0).argmax(axis=0)

    def mcnemar(p1):
        b = int(((p1 == y) & (maj_pred != y)).sum())
        c = int(((p1 != y) & (maj_pred == y)).sum())
        nn = b + c
        p = 1.0 if nn == 0 else min(2 * min(binom_sf(min(b, c), nn, .5),
                                            1 - binom_sf(min(b, c) + 1, nn, .5)), 1.0)
        return b, c, round(p, 4)

    # per-class recall (best-template preds) for balanced accuracy
    perclass = {}
    for i, c in enumerate(cn):
        m = y == i
        perclass[c] = {'n_test': int(m.sum()),
                       'acc': round(float((bpred[m] == i).mean()), 4)}
    ns = [c for c in perclass if perclass[c]['n_test'] > 1]
    bal16 = round(sum(v['acc'] for v in perclass.values()) / 16, 4)
    bal12 = round(sum(perclass[c]['acc'] for c in ns) / len(ns), 4)

    kb = int((bpred == y).sum())
    out = {
        'date': '2026-12-07',
        'protocol': 'corrected 11-template zero-shot (scripts/zero_shot_fixed_20261204.py templates), '
                    'open_clip preprocess, per-image cosine argmax; ensemble = argmax of mean template cosine',
        'n_test': n, 'majority_baseline_pct': round(float((maj_pred == y).mean()) * 100, 2),
        'templates': per,
        'best_template': bname,
        'best_acc_pct': per[bname]['acc_pct'],
        'ensemble_acc_pct': round(float((ens == y).mean()) * 100, 2),
        'mcnemar_best_vs_majority': dict(zip(('b', 'c', 'exact_p_two_sided'), mcnemar(bpred))),
        'mcnemar_ensemble_vs_majority': dict(zip(('b', 'c', 'exact_p_two_sided'), mcnemar(ens))),
        'binomial_best_vs_uniform': {'n_correct': kb,
                                     'p_one_sided': round(binom_sf(kb, n, 1 / 16), 6)},
        'balanced_accuracy_16': bal16,
        'balanced_accuracy_12_excl_singletons': bal12,
        'per_class_best_template': perclass,
        'per_image_preds_best': bpred.tolist(),
        'per_image_preds_ensemble': ens.tolist(),
        'elapsed_s': round(time.time() - t0, 1),
    }
    json.dump(out, open(os.path.join(REPO, 'results', 'bioclip2_zs_fixed_20261207.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if 'per_image' not in k and k != 'per_class_best_template'}, indent=1))

if __name__ == '__main__':
    main()
