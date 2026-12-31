"""
M7 fix: WiSE-FT ensemble (original CLIP + fine-tuned CLIP) on TPDD.
Memory-safe: one CLIP model in GPU at a time; logits cached on CPU.

Protocol: K=5, 15 seeds, DFN-CLIP ViT-L/14, paper's winner config (lr=2e-5, ep=100).
α optimized on validation via softmax-probability weighted average.

Output: results/wisefit_k5_20261204.json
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
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from dataset import TPDDDataset, TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn
from coop_experiment import kshot_subset_idx
import open_clip

NC = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_OFFSET = 500
CKPT = os.path.join(REPO, "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin")
MODEL_NAME = "ViT-L-14"
LR_BEST = 2e-5
EP_BEST = 100
HEAD_LR = 1e-3
VAL_EVERY = 10

class IndexSubset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        return self.base[int(self.indices[i])]

def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

def get_all_logits(model, head, loader, device):
    """Get logits for all batches in loader. Returns (logits, labels)."""
    model.eval()
    if head is not None:
        head.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            img = batch["image"].to(device)
            lab = batch["label"].numpy()
            feat = model.encode_image(img)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            if head is not None:
                logits = head(feat)
            else:
                logits = feat
            all_logits.append(logits.cpu().numpy().astype(np.float64))
            all_labels.append(lab)
    return np.vstack(all_logits), np.concatenate(all_labels)

def train_finetune(model, head, train_dl, val_dl, lr, epochs, seed):
    torch.manual_seed(seed)
    nn.init.kaiming_uniform_(head.weight, a=5)
    nn.init.zeros_(head.bias)
    vis_params = [p for p in model.visual.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": vis_params, "lr": lr, "weight_decay": 0.0},
        {"params": [head.weight, head.bias], "lr": HEAD_LR, "weight_decay": 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    best_val = -1.0
    best_state_vis = None
    best_state_head = None
    scaler = torch.cuda.amp.GradScaler()
    for ep in range(epochs):
        model.train(); head.train()
        for batch in train_dl:
            img = batch["image"].to(DEVICE)
            lab = batch["label"].to(DEVICE)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                feat = model.encode_image(img)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                loss = crit(head(feat), lab)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(vis_params + [head.weight, head.bias], 1.0)
            scaler.step(optimizer)
            scaler.update()
        if (ep + 1) % VAL_EVERY == 0 or ep == epochs - 1:
            scheduler.step()
            model.eval(); head.eval()
            val_correct = 0; val_total = 0
            with torch.no_grad():
                for batch in val_dl:
                    img = batch["image"].to(DEVICE)
                    lab = batch["label"].to(DEVICE)
                    feat = model.encode_image(img)
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                    pred = head(feat).argmax(1)
                    val_correct += (pred == lab).sum().item()
                    val_total += lab.size(0)
            val_acc = val_correct / val_total
            if val_acc > best_val:
                best_val = val_acc
                best_state_vis = {k: v.cpu().clone() for k, v in model.visual.state_dict().items()}
                best_state_head = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    if best_state_vis is not None:
        model.visual.load_state_dict(best_state_vis)
        model.visual.to(DEVICE)
        head.load_state_dict(best_state_head)
        head.to(DEVICE)
    return best_val

def main():
    t0 = time.time()
    K = 5
    seeds = list(range(15))
    print(f"WiSE-FT: K={K}, {len(seeds)} seeds, DFN-CLIP ViT-L/14", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    ds_val = TPDDDataset('validation', transform=EVAL_TRANSFORM)
    ds_test = TPDDDataset('test', transform=EVAL_TRANSFORM)
    val_dl = DataLoader(ds_val, batch_size=32, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn)
    test_dl = DataLoader(ds_test, batch_size=32, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn)

    # Step 1: Compute original CLIP zero-shot logits (val + test) — ONE model in GPU
    print("\n[1/2] Computing original CLIP zero-shot logits...", flush=True)
    model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=CKPT)
    model = model.eval().to(DEVICE)
    tok = open_clip.get_tokenizer(MODEL_NAME)
    class_names = ds_test.class_names
    prompts = [f"a photo of a tobacco leaf with {n.replace('_', ' ')}" if n != 'healthy'
               else "a photo of a healthy tobacco leaf" for n in class_names]
    with torch.no_grad():
        text_toks = tok(prompts).to(DEVICE)
        text_embeds = model.encode_text(text_toks)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        text_embeds_np = text_embeds.cpu().numpy().astype(np.float64)

    def zero_shot_logits(loader):
        all_l, all_lab = [], []
        with torch.no_grad():
            for batch in loader:
                img = batch["image"].to(DEVICE)
                lab = batch["label"].numpy()
                feat = model.encode_image(img)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                logits = feat.cpu().numpy().astype(np.float64) @ text_embeds_np.T
                all_l.append(logits)
                all_lab.append(lab)
        return np.vstack(all_l), np.concatenate(all_lab)

    val_logits_orig, val_labels = zero_shot_logits(val_dl)
    test_logits_orig, test_labels = zero_shot_logits(test_dl)
    val_acc_orig = (val_logits_orig.argmax(1) == val_labels).mean() * 100
    test_acc_orig = (test_logits_orig.argmax(1) == test_labels).mean() * 100
    print(f"  Original CLIP: val={val_acc_orig:.1f}% test={test_acc_orig:.1f}%", flush=True)
    del model
    torch.cuda.empty_cache()

    # Step 2: For each seed, fine-tune CLIP, get logits, free GPU
    ds_train = TPDDDataset('train', transform=TRAIN_TRANSFORM)
    y_train = np.array([ds_train.name_to_idx[l] for l in ds_train.class_labels])

    results = []
    for seed in seeds:
        print(f"\n[2/2] seed={seed}: fine-tuning...", flush=True)
        support_idx = kshot_subset_idx(y_train, K, seed + SEED_OFFSET)
        sub_ds = IndexSubset(ds_train, support_idx)
        sub_dl = DataLoader(sub_ds, batch_size=8, shuffle=True, num_workers=2, worker_init_fn=worker_init_fn)

        # Load fresh CLIP for fine-tuning
        ft_model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=CKPT)
        ft_model = ft_model.to(DEVICE)
        for p in ft_model.visual.parameters():
            p.requires_grad = True
        ft_head = nn.Linear(ft_model.visual.output_dim, NC).to(DEVICE)

        best_val = train_finetune(ft_model, ft_head, sub_dl, val_dl, LR_BEST, EP_BEST, seed)

        # Get fine-tuned logits on val + test
        val_logits_ft, _ = get_all_logits(ft_model, ft_head, val_dl, DEVICE)
        test_logits_ft, _ = get_all_logits(ft_model, ft_head, test_dl, DEVICE)
        test_acc_ft = (test_logits_ft.argmax(1) == test_labels).mean() * 100

        # Free GPU
        del ft_model, ft_head
        torch.cuda.empty_cache()

        # WiSE-FT: optimize α on validation (softmax probs)
        val_po = softmax(val_logits_orig)
        val_pf = softmax(val_logits_ft)
        best_alpha, best_va = 0.5, -1
        for a in np.arange(0, 1.05, 0.05):
            acc = (a * val_po + (1-a) * val_pf).argmax(1)
            acc = (acc == val_labels).mean() * 100
            if acc > best_va:
                best_va = acc
                best_alpha = round(float(a), 2)

        # Test with best α
        test_po = softmax(test_logits_orig)
        test_pf = softmax(test_logits_ft)
        ens = best_alpha * test_po + (1 - best_alpha) * test_pf
        test_acc_ens = (ens.argmax(1) == test_labels).mean() * 100

        results.append({
            "seed": seed, "val_acc_ft": round(best_val*100, 2),
            "best_alpha": best_alpha, "best_val_acc": round(best_va, 2),
            "test_acc_orig": round(test_acc_orig, 2),
            "test_acc_ft": round(test_acc_ft, 2),
            "test_acc_ens": round(test_acc_ens, 2),
        })
        print(f"  ft={test_acc_ft:.1f}% ens={test_acc_ens:.1f}% α={best_alpha:.2f}", flush=True)

    # Summary
    a_o = [r["test_acc_orig"] for r in results]
    a_f = [r["test_acc_ft"] for r in results]
    a_e = [r["test_acc_ens"] for r in results]
    al = [r["best_alpha"] for r in results]
    summary = {
        "K": K, "model": "DFN-CLIP ViT-L/14", "n_seeds": len(seeds),
        "config": f"lr={LR_BEST}, ep={EP_BEST} (paper's K=5 DFN winner)",
        "original_zero_shot": {"mean": round(float(np.mean(a_o)),1), "std": round(float(np.std(a_o,ddof=1)),1)},
        "fine_tuned": {"mean": round(float(np.mean(a_f)),1), "std": round(float(np.std(a_f,ddof=1)),1)},
        "wiseft_ensemble": {"mean": round(float(np.mean(a_e)),1), "std": round(float(np.std(a_e,ddof=1)),1),
                            "mean_alpha": round(float(np.mean(al)),2)},
        "per_seed": results,
        "elapsed_s": round(time.time()-t0, 1),
        "note": "M7: WiSE-FT ensemble. α on validation softmax probs. Original=zero-shot, FT=encoder+head.",
    }
    out = os.path.join(REPO, "results/wisefit_k5_20261204.json")
    json.dump(summary, open(out,'w'), indent=2)
    print(f"\n=== SUMMARY ===", flush=True)
    print(f"Original: {np.mean(a_o):.1f}±{np.std(a_o,ddof=1):.1f}%", flush=True)
    print(f"Fine-tuned: {np.mean(a_f):.1f}±{np.std(a_f,ddof=1):.1f}%", flush=True)
    print(f"WiSE-FT: {np.mean(a_e):.1f}±{np.std(a_e,ddof=1):.1f}%  (α={np.mean(al):.2f})", flush=True)
    print(f"ResNet-18 (paper, matched): 64.9%", flush=True)
    print(f"Saved: {out} ({summary['elapsed_s']}s)", flush=True)

if __name__ == '__main__':
    main()
