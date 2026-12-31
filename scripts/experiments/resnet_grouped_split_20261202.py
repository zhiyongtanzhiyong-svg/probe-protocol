"""
ResNet-18 fine-tuning on the grouped split.
Protocol: 9-config grid (LR x epochs), stage-1 selection (3 seeds), stage-2 (15 seeds).
Architecture: ResNetBaseline (ResNet-18 + MLP head) -- same as canonical protocol.
Split: same grouped split as grouped_split_probe_20261202.py (seed 42, per-class reset).
Supports checkpoint/resume: saves progress after each run.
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
import os, sys, json, time, re, glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from collections import defaultdict, Counter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from dataset import TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn
from model_zoo import ResNetBaseline, set_seed

ROOT = REPO
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'resnet_grouped_split_20261202.json')
CKPT = os.path.join(DATA, 'resnet_grouped_split_20261202_ckpt.json')
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NC = 16
BATCH = 32
NUM_WORKERS = 4
VAL_EVERY = 10
LR_GRID = [3e-4, 1e-3, 3e-3]
EPOCH_GRID = [30, 100, 300]
STAGE1_SEEDS = [0, 1, 2]
STAGE2_SEEDS = list(range(15))

CLASSES = ['anthracnose','black_shank','brown_spot','cmv','frog_eye','genetic_abnormality',
           'healthy','nematodes','potato_tuber_moth','pvy','sunscald','target_spot',
           'tmv','tswv','weather_fleck','wildfire']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

def get_group_key(image_path):
    basename = os.path.basename(image_path)
    name = os.path.splitext(basename)[0]
    m = re.search(r'IMG_(\d+)', name)
    if m:
        tv_m = re.match(r'(TV\d+_\d+)_IMG_\d+', name)
        if tv_m: return f'{tv_m.group(1)}_IMG_{m.group(1)}'
        return f'IMG_{m.group(1)}'
    return name

def create_grouped_split():
    all_images = []
    for split in ['train', 'test', 'validation']:
        with open(os.path.join(DATA, 'tpdd', split, 'labels.json')) as f:
            for item in json.load(f):
                full_path = os.path.join(DATA, 'tpdd', split, item['image'])
                all_images.append((full_path, item['label']))

    groups = defaultdict(list)
    for img, label in all_images:
        groups[get_group_key(img)].append((img, label))

    group_class = {}
    for g, members in groups.items():
        mc = Counter([m[1] for m in members]).most_common(1)[0][0]
        group_class[g] = mc

    class_groups = defaultdict(list)
    for g, cls in group_class.items():
        class_groups[cls].append(g)

    n_test_groups, n_val_groups = 71, 71
    total_groups = len(groups)
    test_groups, val_groups = set(), set()

    for cls, glist in sorted(class_groups.items()):
        n_cls = len(glist)
        n_t = max(1, round(n_cls * n_test_groups / total_groups)) if n_cls > 2 else (1 if n_cls == 1 else 0)
        n_v = max(1, round(n_cls * n_val_groups / total_groups)) if n_cls > 2 else (0 if n_cls == 1 else 1)
        n_t = min(n_t, n_cls - 1) if n_cls > 1 else 0
        n_v = min(n_v, n_cls - n_t - 1) if n_cls > n_t + 1 else 0
        np.random.seed(42)
        shuffled = list(glist)
        np.random.shuffle(shuffled)
        for g in shuffled[:n_t]: test_groups.add(g)
        for g in shuffled[n_t:n_t+n_v]: val_groups.add(g)

    train_imgs, val_imgs, test_imgs = [], [], []
    for img, label in all_images:
        g = get_group_key(img)
        if g in test_groups: test_imgs.append((img, label))
        elif g in val_groups: val_imgs.append((img, label))
        else: train_imgs.append((img, label))

    return train_imgs, val_imgs, test_imgs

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

def main():
    t0 = time.time()
    print(f"Device: {DEVICE}", flush=True)
    print(f"Torch: {torch.__version__}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"num_workers: {NUM_WORKERS}", flush=True)

    # Load checkpoint if exists
    ckpt = load_ckpt()
    if ckpt:
        print(f"\nResuming from checkpoint:", flush=True)
        print(f"  stage={ckpt['stage']}, completed_runs={len(ckpt.get('completed_runs', []))}", flush=True)
    else:
        ckpt = {'stage': 'stage1', 'config_scores': {}, 'completed_runs': [],
                'stage2_per_seed': [], 'stage2_completed': []}
        print("\nStarting fresh.", flush=True)

    train_imgs, val_imgs, test_imgs = create_grouped_split()
    n_train, n_val, n_test = len(train_imgs), len(val_imgs), len(test_imgs)
    print(f"Grouped split: train={n_train}, val={n_val}, test={n_test}", flush=True)

    train_ds = SimpleDataset(train_imgs, TRAIN_TRANSFORM)
    val_ds = SimpleDataset(val_imgs, EVAL_TRANSFORM)
    test_ds = SimpleDataset(test_imgs, EVAL_TRANSFORM)

    train_loader = DataLoader(train_ds, BATCH, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=True, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_ds, BATCH, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=True, worker_init_fn=worker_init_fn)
    test_loader = DataLoader(test_ds, BATCH, shuffle=False, num_workers=NUM_WORKERS,
                             pin_memory=True, worker_init_fn=worker_init_fn)

    # ---- Stage 1: 9 configs x 3 seeds ----
    if ckpt['stage'] == 'stage1':
        print(f"\n=== Stage 1: Config selection (9 configs x 3 seeds) ===", flush=True)
        for lr in LR_GRID:
            for epochs in EPOCH_GRID:
                config_key = f"lr={lr},ep={epochs}"
                val_accs = []
                for seed in STAGE1_SEEDS:
                    run_key = f"stage1:{config_key}:seed{seed}"
                    if run_key in ckpt['completed_runs']:
                        # Already done, reload from stored val_accs
                        stored = ckpt['val_accs_detail'].get(run_key)
                        if stored is not None:
                            val_accs.append(stored)
                            continue
                    t_run = time.time()
                    best_val, _ = run_one(lr, epochs, seed, train_loader, val_loader, test_loader)
                    val_accs.append(best_val)
                    ckpt['completed_runs'].append(run_key)
                    if 'val_accs_detail' not in ckpt:
                        ckpt['val_accs_detail'] = {}
                    ckpt['val_accs_detail'][run_key] = best_val
                    save_ckpt(ckpt)
                    print(f"  {config_key} seed{seed}: val={best_val*100:.1f}% "
                          f"({time.time()-t_run:.0f}s)", flush=True)

                if len(val_accs) == len(STAGE1_SEEDS):
                    mean_val = np.mean(val_accs)
                    ckpt['config_scores'][config_key] = round(float(mean_val), 4)
                    save_ckpt(ckpt)
                    print(f"  {config_key}: mean_val={mean_val*100:.1f}%", flush=True)

        # All stage 1 done
        best_config = max(ckpt['config_scores'], key=ckpt['config_scores'].get)
        ckpt['best_config'] = best_config
        ckpt['stage'] = 'stage2'
        save_ckpt(ckpt)
        print(f"\n  Best config: {best_config} "
              f"(val={ckpt['config_scores'][best_config]*100:.1f}%)", flush=True)
    elif ckpt['stage'] == 'stage2':
        best_config = ckpt['best_config']
        print(f"\nResuming stage 2 with best_config={best_config}", flush=True)
    else:
        print("\nAll done. Writing final output.", flush=True)

    best_lr, best_ep = ckpt['best_config'].split(',')
    best_lr_val = float(best_lr.split('=')[1])
    best_ep_val = int(best_ep.split('=')[1])

    # ---- Stage 2: 15 seeds with best config ----
    if ckpt['stage'] == 'stage2':
        n_done = len(ckpt['stage2_completed'])
        print(f"\n=== Stage 2: 15 seeds with lr={best_lr_val}, epochs={best_ep_val} "
              f"({n_done}/15 done) ===", flush=True)
        for seed in STAGE2_SEEDS:
            run_key = f"stage2:seed{seed}"
            if run_key in ckpt['stage2_completed']:
                continue
            t_run = time.time()
            best_val, test_acc = run_one(best_lr_val, best_ep_val, seed,
                                         train_loader, val_loader, test_loader)
            ckpt['stage2_completed'].append(run_key)
            ckpt['stage2_per_seed'].append({'seed': seed, 'test': float(test_acc),
                                            'val': float(best_val),
                                            'elapsed_s': round(time.time() - t_run, 1)})
            save_ckpt(ckpt)
            print(f"  Seed {seed:2d}: test={test_acc*100:.1f}% (best_val={best_val*100:.1f}%) "
                  f"({time.time()-t_run:.0f}s)", flush=True)

        ckpt['stage'] = 'done'
        save_ckpt(ckpt)

    # ---- Final: collect results ----
    test_accs = [s['test'] for s in ckpt['stage2_per_seed']]
    mean_acc = np.mean(test_accs)
    sd_acc = np.std(test_accs, ddof=1)
    print(f"\n=== Result: {mean_acc*100:.1f}% +/- {sd_acc*100:.1f}% (n={len(test_accs)}) ===",
          flush=True)

    clip_gs = json.load(open(os.path.join(RESULTS, 'grouped_split_results_20261202.json')))
    clip_c1 = clip_gs['dfn_clip_probe']['C1_acc']
    clip_best = clip_gs['dfn_clip_probe']['best_C_acc']
    print(f"\n=== Comparison (grouped split, {n_test} test images) ===", flush=True)
    print(f"  CLIP probe C=1:        {clip_c1*100:.1f}%", flush=True)
    print(f"  CLIP probe best-C:     {clip_best*100:.1f}%", flush=True)
    print(f"  ResNet-18 (this run):  {mean_acc*100:.1f}% +/- {sd_acc*100:.1f}%", flush=True)
    print(f"  ResNet - CLIP best-C:  {(mean_acc-clip_best)*100:+.1f}pp", flush=True)

    results = {
        'date': '2026-12-02',
        'purpose': 'ResNet-18 fine-tuning on grouped split',
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'torch': torch.__version__,
        'arch': 'ResNetBaseline (ResNet-18 + MLP head, ImageNet-pretrained)',
        'split': {'train': n_train, 'val': n_val, 'test': n_test},
        'protocol': {
            'optimizer': 'AdamW', 'weight_decay': 0.01,
            'scheduler': 'CosineAnnealingLR (per-epoch)',
            'grad_clip': 1.0, 'batch': BATCH, 'val_every': VAL_EVERY,
            'num_workers': NUM_WORKERS,
            'grid': [{'lr': lr, 'epochs': ep} for lr in LR_GRID for ep in EPOCH_GRID],
        },
        'config_scores': ckpt['config_scores'],
        'best_config': ckpt['best_config'],
        'stage2': {
            'mean_acc': round(float(mean_acc), 4),
            'sd': round(float(sd_acc), 4),
            'n_seeds': len(test_accs),
            'per_seed': [round(float(a), 4) for a in test_accs],
        },
        'comparison': {
            'clip_probe_C1': clip_c1,
            'clip_probe_bestC': clip_best,
            'resnet_finetuned': round(float(mean_acc), 4),
            'resnet_minus_clip_bestC_pp': round(float((mean_acc - clip_best) * 100), 1),
        },
        'elapsed_sec': round(time.time() - t0, 1),
    }

    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT} ({results['elapsed_sec']}s)", flush=True)

if __name__ == '__main__':
    main()
