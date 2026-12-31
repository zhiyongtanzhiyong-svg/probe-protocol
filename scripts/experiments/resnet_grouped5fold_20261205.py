"""
ResNet-18 fine-tuning on the CORRECTED source-leaf-grouped 5-fold split.

Grouping key: (class, IMG_number) — TV prefix excluded, so TV6 crops group with their TV3 whole-leaf source.
Same fold assignment as grouped5fold_probe_20261205.py (StratifiedGroupKFold, seed 42, groups as str keys).
Per fold: 9-config grid (3 LR x 3 epochs), stage-1 selection (3 seeds), stage-2 (15 seeds) on the fold's test partition.
Validation for config selection: 20% of the fold's training images drawn as whole groups.

Output: results/resnet_grouped5fold_20261205.json (+ checkpoint for resume)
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
import os, sys, json, time, re
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from collections import defaultdict, Counter
from sklearn.model_selection import StratifiedGroupKFold

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from dataset import TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn
from model_zoo import ResNetBaseline, set_seed

ROOT = REPO
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'resnet_grouped5fold_20261205.json')
CKPT = os.path.join(DATA, 'resnet_grouped5fold_20261205_ckpt.json')
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NC = 16
BATCH = 32
NUM_WORKERS = 4
VAL_EVERY = 10
LR_GRID = [3e-4, 1e-3, 3e-3]
EPOCH_GRID = [30, 100, 300]
STAGE1_SEEDS = [0, 1, 2]
STAGE2_SEEDS = list(range(15))
N_FOLDS = 5
SEED = 42

CLASSES = ['anthracnose','black_shank','brown_spot','cmv','frog_eye','genetic_abnormality',
           'healthy','nematodes','potato_tuber_moth','pvy','sunscald','target_spot',
           'tmv','tswv','weather_fleck','wildfire']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

def get_group_key(image_path, label):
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

class SimpleDataset(Dataset):
    def __init__(self, image_label_list, transform):
        self.items = image_label_list
        self.transform = transform
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        full_path, label = self.items[i]
        from PIL import Image
        img = Image.open(full_path).convert('RGB')
        img = self.transform(img)
        label_idx = CLASS_TO_IDX.get(label, 0)
        return {'image': img, 'label': torch.tensor(label_idx, dtype=torch.long)}

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    correct, total = 0, 0
    for batch in loader:
        imgs = batch['image'].to(DEVICE)
        labels = batch['label'].to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        correct += (out.argmax(1) == labels).sum().item()
        total += len(labels)
    return correct / total

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        imgs = batch['image'].to(DEVICE)
        labels = batch['label'].to(DEVICE)
        out = model(imgs)
        correct += (out.argmax(1) == labels).sum().item()
        total += len(labels)
    return correct / total

def run_one(lr, epochs, seed, train_loader, val_loader, test_loader):
    set_seed(seed)
    model = ResNetBaseline(num_classes=NC).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    best_val = 0.0
    best_state = None
    for epoch in range(epochs):
        train_one_epoch(model, train_loader, optimizer, criterion)
        scheduler.step()
        if (epoch + 1) % VAL_EVERY == 0 or epoch == epochs - 1:
            val_acc = evaluate(model, val_loader)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(DEVICE)
    test_acc = evaluate(model, test_loader)
    return best_val, test_acc

def save_ckpt(ckpt):
    tmp = CKPT + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(ckpt, f, indent=2)
    os.replace(tmp, CKPT)

def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT) as f:
            return json.load(f)
    return None

def make_fold_split():
    items = load_all()
    paths = [it[0] for it in items]
    labels = np.array([CLASS_TO_IDX[it[1]] for it in items])
    gkeys = np.array([str(get_group_key(it[0], it[1])) for it in items])
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(np.zeros(len(paths)), labels, groups=gkeys)):
        tr_groups = sorted(set(gkeys[tr_idx]))
        rng = np.random.RandomState(SEED + fold)
        perm = rng.permutation(len(tr_groups))
        n_val_groups = max(1, round(len(tr_groups) * 0.2))
        val_groups = set(np.array(tr_groups)[perm[:n_val_groups]])
        val_mask = np.array([g in val_groups for g in gkeys[tr_idx]])
        val_idx = tr_idx[val_mask]
        fit_idx = tr_idx[~val_mask]
        fit_groups = set(gkeys[fit_idx]); test_groups = set(gkeys[te_idx]); val_g = set(gkeys[val_idx])
        assert not (fit_groups & test_groups)
        assert not (val_g & test_groups)
        folds.append({'fit': fit_idx.tolist(), 'val': val_idx.tolist(), 'test': te_idx.tolist()})
    return items, folds

def main():
    t0 = time.time()
    print(f"Device: {DEVICE}", flush=True)
    items, folds = make_fold_split()
    print(f"Folds: {[ (len(f['fit']), len(f['val']), len(f['test'])) for f in folds ]}", flush=True)

    ckpt = load_ckpt()
    if ckpt and ckpt.get('completed_runs'):
        print(f"Resuming: {len(ckpt['completed_runs'])} runs done", flush=True)
    else:
        ckpt = {'completed_runs': [], 'val_accs_detail': {}, 'config_scores': {}, 'stage2_per_seed': [], 'stage2_completed': []}

    results = {'date': '2026-12-05',
               'purpose': 'ResNet-18 fine-tune on corrected source-leaf-grouped 5-fold split',
               'grouping_key': '(label, IMG_NNNN); TV prefix excluded',
               'folds': []}

    for fold, f in enumerate(folds):
        fit_items = [(os.path.join(DATA, 'tpdd', items[i][2], items[i][0]), items[i][1]) for i in f['fit']]
        val_items = [(os.path.join(DATA, 'tpdd', items[i][2], items[i][0]), items[i][1]) for i in f['val']]
        test_items = [(os.path.join(DATA, 'tpdd', items[i][2], items[i][0]), items[i][1]) for i in f['test']]
        train_loader = DataLoader(SimpleDataset(fit_items, TRAIN_TRANSFORM), BATCH, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=True, worker_init_fn=worker_init_fn)
        val_loader = DataLoader(SimpleDataset(val_items, EVAL_TRANSFORM), BATCH, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=True, worker_init_fn=worker_init_fn)
        test_loader = DataLoader(SimpleDataset(test_items, EVAL_TRANSFORM), BATCH, shuffle=False,
                                 num_workers=NUM_WORKERS, pin_memory=True, worker_init_fn=worker_init_fn)

        # stage 1: 9 configs x 3 seeds
        scores = {}
        for lr in LR_GRID:
            for epochs in EPOCH_GRID:
                key = f"lr={lr},ep={epochs}"
                val_accs = []
                for seed in STAGE1_SEEDS:
                    rk = f"fold{fold}:{key}:seed{seed}"
                    if rk in ckpt['completed_runs']:
                        val_accs.append(ckpt['val_accs_detail'][rk]); continue
                    tv, _ = run_one(lr, epochs, seed, train_loader, val_loader, test_loader)
                    val_accs.append(tv)
                    ckpt['completed_runs'].append(rk)
                    ckpt['val_accs_detail'][rk] = tv
                    save_ckpt(ckpt)
                    print(f"  fold{fold} {key} seed{seed}: val={tv*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
                scores[key] = float(np.mean(val_accs))
        best_key = max(scores, key=scores.get)
        print(f"fold{fold}: best config {best_key} (mean val {scores[best_key]*100:.1f}%)", flush=True)
        lr_b, ep_b = [float(x.split('=')[1]) for x in best_key.split(',')]

        # stage 2: 15 seeds at best config
        stage2_tests = []
        for seed in STAGE2_SEEDS:
            rk = f"fold{fold}:stage2:{best_key}:seed{seed}"
            if rk in ckpt['stage2_completed']:
                stage2_tests.append(ckpt['val_accs_detail'][rk]); continue
            _, test_acc = run_one(lr_b, int(ep_b), seed, train_loader, val_loader, test_loader)
            stage2_tests.append(test_acc)
            ckpt['stage2_completed'].append(rk)
            ckpt['val_accs_detail'][rk] = test_acc
            save_ckpt(ckpt)
            print(f"  fold{fold} stage2 seed{seed}: test={test_acc*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)

        results['folds'].append({'fold': fold, 'best_config': best_key,
                                 'stage2_mean_test': round(float(np.mean(stage2_tests)), 4),
                                 'stage2_sd_test': round(float(np.std(stage2_tests, ddof=1)), 4),
                                 'n_fit': len(f['fit']), 'n_val': len(f['val']), 'n_test': len(f['test'])})
        print(f"fold{fold} DONE: stage2 mean test = {np.mean(stage2_tests)*100:.1f}% +/- {np.std(stage2_tests, ddof=1)*100:.1f}%", flush=True)

    accs = [f['stage2_mean_test'] for f in results['folds']]
    results['summary'] = {'mean_test': round(float(np.mean(accs)), 4), 'sd_test': round(float(np.std(accs, ddof=1)), 4),
                          'per_fold': accs}
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResNet grouped 5-fold mean test = {np.mean(accs)*100:.1f}% +/- {np.std(accs, ddof=1)*100:.1f}%", flush=True)
    print(f"Saved: {OUT}", flush=True)

if __name__ == '__main__':
    main()
