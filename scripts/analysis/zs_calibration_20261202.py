"""
Zero-shot calibration + modality gap correction.
File formats:
  DFN:  canonical_clip_features_dfn.npz -> train(1295,768), train_y, test(138,768), test_y
  LAION: clip_features_laion_clean.npz -> train_feats, train_labels, test_feats, test_labels
  Val:  val_features_dfn.npz / val_features_laion.npz -> features(138,768), labels(138,)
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
import os, json
import numpy as np
import torch
import open_clip
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'zs_calibration_20261202.json')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CLASSES = [
    'healthy', 'wildfire', 'target spot', 'frog-eye', 'black shank',
    'leaf mold', 'anthracnose', 'angular leaf spot', 'black spot',
    'PVY', 'TMV', 'TSWV', 'CMV', 'genetic abnormality', 'red spot', 'bacterial wilt'
]
TEMPLATE = "A photo of a tobacco leaf with {}."
CKPT_PATHS = {
    'dfn_clip': 'checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin',
    'laion2b': 'checkpoints/clip_vitl14_laion2b/open_clip_pytorch_model.bin',
}
FEAT_FILES = {
    'dfn_clip': ('data/canonical_clip_features_dfn.npz', 'test', 'test_y'),
    'laion2b': ('data/clip_features_laion_clean.npz', 'test_feats', 'test_labels'),
}
VAL_FILES = {
    'dfn_clip': 'data/val_features_dfn.npz',
    'laion2b': 'data/val_features_laion.npz',
}

def get_text_proto(model, tokenizer, device):
    texts = [TEMPLATE.format(c) for c in CLASSES]
    tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        tf = model.encode_text(tokens)
    tf = tf / tf.norm(dim=-1, keepdim=True)
    return tf.cpu().numpy()

def main():
    results = {}
    for name in CKPT_PATHS:
        print(f"\n=== {name} ===")
        model, _, _ = open_clip.create_model_and_transforms('ViT-L-14', pretrained=CKPT_PATHS[name], device=DEVICE)
        tokenizer = open_clip.get_tokenizer('ViT-L-14')
        model.eval()

        # Load test features
        fpath, fkey, lkey = FEAT_FILES[name]
        d = np.load(os.path.join(ROOT, fpath), allow_pickle=True)
        test_feats = d[fkey].astype(np.float32)
        test_labels = d[lkey].astype(int)
        test_feats = test_feats / (np.linalg.norm(test_feats, axis=-1, keepdims=True) + 1e-8)
        print(f"  Test: {len(test_labels)} images")

        # Load validation for prior fitting
        vd = np.load(VAL_FILES[name], allow_pickle=True)
        val_labels = vd['labels'].astype(int)
        class_counts = np.bincount(val_labels, minlength=16).astype(float)
        log_prior = np.log(class_counts / class_counts.sum() + 1e-8)
        print(f"  Val prior: {class_counts.astype(int).tolist()}")

        # Text prototypes
        tp = get_text_proto(model, tokenizer, DEVICE)

        # 1. Baseline
        sims = test_feats @ tp.T
        pred = sims.argmax(axis=1)
        acc_b = accuracy_score(test_labels, pred)
        bal_b = balanced_accuracy_score(test_labels, pred, adjusted=False)

        # 2. + Prior
        pred_p = (sims + log_prior).argmax(axis=1)
        acc_p = accuracy_score(test_labels, pred_p)
        bal_p = balanced_accuracy_score(test_labels, pred_p, adjusted=False)

        # 3. Centered text (modality gap fix)
        tp_c = tp - tp.mean(axis=0, keepdims=True)
        tp_c = tp_c / (np.linalg.norm(tp_c, axis=-1, keepdims=True) + 1e-8)
        sims_c = test_feats @ tp_c.T
        pred_c = sims_c.argmax(axis=1)
        acc_c = accuracy_score(test_labels, pred_c)
        bal_c = balanced_accuracy_score(test_labels, pred_c, adjusted=False)

        # 4. Centered + Prior
        pred_cp = (sims_c + log_prior).argmax(axis=1)
        acc_cp = accuracy_score(test_labels, pred_cp)
        bal_cp = balanced_accuracy_score(test_labels, pred_cp, adjusted=False)

        # Majority baseline
        maj = np.bincount(test_labels).argmax()
        acc_maj = (test_labels == maj).mean()

        # Per-class
        per_class = {}
        for i, cls in enumerate(CLASSES):
            m = test_labels == i
            if m.sum() > 0:
                per_class[cls] = {
                    'n': int(m.sum()),
                    'r_base': round(float((pred[m] == i).mean()), 3),
                    'r_prior': round(float((pred_p[m] == i).mean()), 3),
                    'r_center': round(float((pred_c[m] == i).mean()), 3),
                    'r_center_prior': round(float((pred_cp[m] == i).mean()), 3),
                }

        results[name] = {
            'n_test': int(len(test_labels)),
            'majority': {'class': CLASSES[maj], 'acc': round(float(acc_maj), 4)},
            'baseline': {'acc': round(float(acc_b), 4), 'bal_acc': round(float(bal_b), 4)},
            'prior': {'acc': round(float(acc_p), 4), 'bal_acc': round(float(bal_p), 4)},
            'centered': {'acc': round(float(acc_c), 4), 'bal_acc': round(float(bal_c), 4)},
            'centered_prior': {'acc': round(float(acc_cp), 4), 'bal_acc': round(float(bal_cp), 4)},
            'per_class': per_class,
        }

        print(f"  Majority:        {acc_maj*100:.1f}%")
        print(f"  Baseline:        {acc_b*100:.1f}%  (bal {bal_b*100:.1f}%)")
        print(f"  +Prior:          {acc_p*100:.1f}%  (bal {bal_p*100:.1f}%)")
        print(f"  Centered:        {acc_c*100:.1f}%  (bal {bal_c*100:.1f}%)")
        print(f"  Centered+Prior:  {acc_cp*100:.1f}%  (bal {bal_cp*100:.1f}%)")

    results['meta'] = {'date': '2026-12-02', 'template': TEMPLATE, 'n_classes': 16,
                       'purpose': 'zero-shot calibration experiment'}
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT}")

if __name__ == '__main__':
    main()
