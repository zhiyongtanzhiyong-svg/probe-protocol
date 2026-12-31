"""Field 246-image zero-shot (DFN-CLIP) per-image predictions + McNemar vs majority.
Correct protocol: open_clip preprocess (CLIP normalization), ZH_EN-mapped English prompts."""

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
from PIL import Image
from math import comb

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
from field_eval import ZH_EN

def binom_sf(k, n, p):
    return float(sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1)))

def main():
    t0 = time.time()
    entries = json.load(open(os.path.join(REPO, 'data', 'field', 'labels.json')))
    labels = [e['label'] for e in entries]
    cls = sorted(set(labels))
    l2i = {c: i for i, c in enumerate(cls)}
    ys = np.array([l2i[l] for l in labels])

    import sys as _sys
    ck = _sys.argv[1] if len(_sys.argv) > 1 else 'dfn_clip'
    paths = {'dfn_clip': 'checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin',
             'laion2b': 'checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin'}
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-L-14', pretrained=os.path.join(REPO, paths[ck]))
    model.eval()
    tok = open_clip.get_tokenizer('ViT-L-14')

    # text embeddings: one prompt per field class
    prompts = []
    for c in cls:
        en = ZH_EN.get(c, c)
        prompts.append('a photo of a healthy tobacco leaf' if c == 'healthy'
                       else f'a photo of a tobacco leaf with {en}')
    with torch.no_grad():
        t = model.encode_text(tok(prompts))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()

    feats = []
    with torch.no_grad():
        for i in range(0, len(entries), 16):
            batch = [preprocess(Image.open(os.path.join(REPO, 'data', 'field', e['image'])).convert('RGB'))
                     for e in entries[i:i + 16]]
            x = model.encode_image(torch.stack(batch))
            feats.append((x / x.norm(dim=-1, keepdim=True)).numpy())
            print(f"{min(i+16, len(entries))}/{len(entries)}", end=' \r', flush=True)
    F = np.vstack(feats)
    print()
    sims = F @ t.T
    preds = sims.argmax(axis=1)
    maj = int(np.bincount(ys).argmax())
    b = int(((preds == ys) & (np.full(len(ys), maj) != ys)).sum())
    c = int(((preds != ys) & (np.full(len(ys), maj) == ys)).sum())
    n = b + c
    p = 1.0 if n == 0 else min(2 * min(binom_sf(min(b, c), n, .5), 1 - binom_sf(min(b, c) + 1, n, .5)), 1.0)
    out = {
        'date': '2026-12-07', 'checkpoint': ck, 'n': len(ys),
        'dfn_acc_pct': round(float((preds == ys).mean()) * 100, 1),
        'majority_class': cls[maj], 'majority_pct': round(float((np.full(len(ys), maj) == ys).mean()) * 100, 1),
        'mcnemar_vs_majority': {'b': b, 'c': c, 'exact_p_two_sided': round(p, 4)},
        'per_image_preds': preds.tolist(),
        'elapsed_s': round(time.time() - t0, 1),
    }
    json.dump(out, open(os.path.join(REPO, 'data', f'field_zs_mcnemar_{ck}_20261206.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'per_image_preds'}, indent=1))

if __name__ == '__main__':
    main()
