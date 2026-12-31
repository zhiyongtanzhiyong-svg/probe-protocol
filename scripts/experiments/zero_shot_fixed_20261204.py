"""
F1 fix: Zero-shot rerun with corrected English prompts.

Problems in the original (zero_shot_full_20261025.py):
1. Templates used raw folder names: "black_shank disease", "pvy disease", "tswv disease"
2. "healthy" generated "a photo of a tobacco leaf with healthy disease" (nonsensical)
3. KG templates inserted Chinese text (symptoms from Chinese knowledge graph)
4. KG fallback used Chinese class names in English templates

Fix:
- EN_NAME mapping: folder name -> natural English name
- "healthy" handled specially (no "disease" suffix)
- KG templates: only use if English content available; otherwise excluded
- All 14 templates now use proper English

Output: results/zero_shot_fixed_20261204.json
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
from math import comb
import numpy as np
import torch
from PIL import Image
import dataset as D

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TPDDDataset = D.TPDDDataset
REPO = ROOT
OUT = f'{REPO}/results/zero_shot_fixed_20261204.json'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

CKPTS = {
    'dfn_clip': f'checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin',
    'laion2b': f'checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin',
}

# CORRECTED: Natural English names for each class
EN_NAME = {
    "anthracnose": "anthracnose",
    "black_shank": "black shank",
    "brown_spot": "brown spot",
    "cmv": "cucumber mosaic virus",
    "frog_eye": "frogeye leaf spot",
    "genetic_abnormality": "genetic abnormality",
    "healthy": "healthy",
    "nematodes": "root-knot nematode damage",
    "potato_tuber_moth": "potato tuber moth damage",
    "pvy": "potato virus Y",
    "sunscald": "sunscald",
    "target_spot": "target spot",
    "tmv": "tobacco mosaic virus",
    "tswv": "tomato spotted wilt virus",
    "weather_fleck": "weather fleck",
    "wildfire": "wildfire disease",
}

CN = {"anthracnose": "炭疽病", "black_shank": "黑胫病", "brown_spot": "赤星病",
      "cmv": "黄瓜花叶病毒病", "frog_eye": "蛙眼病", "genetic_abnormality": "遗传异常",
      "healthy": "健康", "nematodes": "根结线虫病", "potato_tuber_moth": "马铃薯块茎蛾",
      "pvy": "马铃薯Y病毒病", "sunscald": "日灼病", "target_spot": "靶斑病",
      "tmv": "烟草普通花叶病毒病", "tswv": "番茄斑萎病毒病", "weather_fleck": "气候斑点病",
      "wildfire": "野火病"}

def make_prompt(template_type, name):
    """Generate a proper English prompt for a given class name."""
    en = EN_NAME.get(name, name.replace('_', ' '))
    cn = CN.get(name, name)

    if template_type == "EN-Label":
        return en
    elif template_type == "CN-Label":
        return cn
    elif template_type == "EN-Photo":
        if name == "healthy":
            return "a photo of a healthy tobacco leaf"
        return f"a photo of a tobacco leaf with {en}"
    elif template_type == "CN-Photo":
        if name == "healthy":
            return "一张健康的烟草叶片照片"
        return f"一张患有{cn}的烟草叶片照片"
    elif template_type == "EN-Symptom":
        if name == "healthy":
            return "a healthy tobacco leaf with no visible symptoms"
        return f"tobacco leaf showing symptoms of {en}"
    elif template_type == "CN-Symptom":
        if name == "healthy":
            return "一张健康的烟草叶片，没有可见症状"
        return f"烟草叶片表现出{cn}的症状"
    elif template_type == "EN-Closeup":
        if name == "healthy":
            return "a close-up photo of a healthy tobacco plant"
        return f"a close-up photo of {en} on a tobacco plant"
    elif template_type == "CN-Closeup":
        if name == "healthy":
            return "一张健康烟草植株的特写照片"
        return f"烟草植株上{cn}的特写照片"
    elif template_type == "EN-Disease":
        if name == "healthy":
            return "a healthy tobacco leaf with no disease"
        return f"{en} on a tobacco leaf"
    elif template_type == "CN-Disease":
        if name == "healthy":
            return "一张没有病害的健康烟草叶片"
        return f"烟草叶片上的{cn}病害"
    elif template_type == "EN-Expert":
        if name == "healthy":
            return "tobacco plant pathology: healthy leaf, no disease present"
        return f"tobacco plant pathology: {en} identification"
    return en


TEMPLATES = ["EN-Label", "CN-Label", "EN-Photo", "CN-Photo",
             "EN-Symptom", "CN-Symptom", "EN-Closeup", "CN-Closeup",
             "EN-Disease", "CN-Disease", "EN-Expert"]


def tensor_to_pil(t):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = t * std + mean
    x = (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


def binom_sf(k, n, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def main():
    t0 = time.time()
    ds = TPDDDataset('test')
    class_names = ds.class_names
    n = len(ds)
    y = np.array([ds.name_to_idx[l] for l in ds.class_labels])
    assert n == 138
    baseline = round(float(np.bincount(y).max() / n) * 100, 2)

    # Show the corrected prompts for verification
    print("=== Corrected prompts (EN-Photo) ===")
    for name in class_names:
        print(f"  {name:25s} -> {make_prompt('EN-Photo', name)}")
    print()

    out = {
        'date': '2026-12-04',
        'fix': 'F1: corrected zero-shot prompts (natural English names, healthy special-cased, KG removed)',
        'n_test': n,
        'majority_baseline_pct': baseline,
        'n_templates': len(TEMPLATES),
        'EN_NAME_mapping': EN_NAME,
        'checkpoints': {},
    }

    import open_clip
    for ck, path in CKPTS.items():
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained=path)
        model = model.eval().to(DEVICE)
        tok = open_clip.get_tokenizer('ViT-L-14')
        with torch.no_grad():
            feats = []
            for i in range(0, n, 16):
                batch = [ds[j]['image'] for j in range(i, min(i + 16, n))]
                clip_imgs = torch.stack([preprocess(tensor_to_pil(img)) for img in batch]).to(DEVICE)
                f = model.encode_image(clip_imgs)
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.cpu().numpy().astype(np.float64))
            imgf = np.vstack(feats)

        sims = []
        for tname in TEMPLATES:
            prompts = [make_prompt(tname, name) for name in class_names]
            with torch.no_grad():
                t = model.encode_text(tok(prompts).to(DEVICE))
                t = t / t.norm(dim=-1, keepdim=True)
                t = t.cpu().numpy().astype(np.float64)
            sims.append(t @ imgf.T)

        S = np.stack(sims)  # [n_templates, 16, N]
        per = {}
        best = (None, -1.0, None)
        for ti, tname in enumerate(TEMPLATES):
            pred = S[ti].argmax(axis=0)
            acc = float((pred == y).mean())
            per[tname] = {'acc_pct': round(acc * 100, 2), 'n_correct': int((pred == y).sum())}
            if acc > best[1]:
                best = (tname, acc, pred)
        bname, bacc, bpred = best
        ens = S.mean(axis=0).argmax(axis=0)
        kb = int((bpred == y).sum())

        out['checkpoints'][ck] = {
            'templates': per,
            'best_template': bname,
            'best_acc_pct': round(bacc * 100, 2),
            'ensemble_acc_pct': round(float((ens == y).mean()) * 100, 2),
            'binomial_vs_uniform_best': {'n_correct': kb, 'p_one_sided': float(binom_sf(kb, n, 1/16))},
            'gap_vs_baseline_pp': round((bacc - baseline / 100) * 100, 2),
        }
        print(f"{ck}: best={bname} {bacc*100:.2f}%  ens={float((ens==y).mean())*100:.2f}%  "
              f"baseline={baseline}%  gap={round((bacc - baseline/100)*100, 2)}pp", flush=True)
        del model
        torch.cuda.empty_cache()

    out['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, 'w'), indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({out['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
    main()
