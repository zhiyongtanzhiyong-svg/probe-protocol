"""B-path: ResNet-18 15-seed full-data fine-tune on SYNTHETIC-EXCLUDED train.

Exact protocol of exp_full_provenance.py (AdamW lr=3e-4, cosine T_max=30,
bs=32, 30 epochs, grad-clip 1.0, best-val selection on the 138-image val split,
15 seeds, ImageNet-pretrained ResNet-18). ONLY change: train images reduced
from 1295 to the 1122 real (non-synthetic) files. Val/test unchanged.
Output: results/synth_excluded_resnet.json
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
import os, json, re, time, sys
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from PIL import Image
from dataset import TPDDDataset, TRAIN_TRANSFORM, EVAL_TRANSFORM, worker_init_fn
from model_zoo import ResNetBaseline, set_seed

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
SYN = re.compile(r"(_aug\d+|_paste\d+|__on__)", re.I)

SEEDS = int(os.environ.get('B_SEEDS','15'))
EPOCHS = 30

def main():
    t0=time.time()
    train_full=TPDDDataset('train',transform=TRAIN_TRANSFORM)
    real_idx=[i for i,it in enumerate(json.load(open(os.path.join(DATA,'tpdd/train/labels.json'))))
              if not SYN.search(it['image'])]
    train_set=Subset(train_full,real_idx)
    print(f"[B] train: {len(real_idx)} real (of {len(train_full)}) files",flush=True)
    val_full=TPDDDataset('validation',transform=EVAL_TRANSFORM)
    test_full=TPDDDataset('test',transform=EVAL_TRANSFORM)
    NC=len(train_full.class_names)
    val_loader=DataLoader(val_full,32,shuffle=False,num_workers=2,worker_init_fn=worker_init_fn)
    test_loader=DataLoader(test_full,32,shuffle=False,num_workers=2,worker_init_fn=worker_init_fn)

    accs=[]; perclass=[]; times=[]
    for seed in range(SEEDS):
        set_seed(seed)
        tl=DataLoader(train_set,batch_size=32,shuffle=True,num_workers=2,worker_init_fn=worker_init_fn)
        model=ResNetBaseline(NC).to(DEVICE)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
        crit=nn.CrossEntropyLoss()
        best_val=0.0; best_state=None; ts=time.time()
        for ep in range(EPOCHS):
            model.train()
            for b in tl:
                img,lbl=b['image'].to(DEVICE),b['label'].to(DEVICE)
                opt.zero_grad(); loss=crit(model(img),lbl); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            sch.step()
            model.eval(); vc=vn=0
            with torch.no_grad():
                for b in val_loader:
                    img,lbl=b['image'].to(DEVICE),b['label'].to(DEVICE)
                    vc+=(model(img).max(1)[1]==lbl).sum().item(); vn+=lbl.size(0)
            va=vc/vn
            if va>best_val:
                best_val=va; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict({k:v.to(DEVICE) for k,v in best_state.items()})
        model.eval(); preds=[]; labels=[]
        with torch.no_grad():
            for b in test_loader:
                img,lbl=b['image'].to(DEVICE),b['label'].to(DEVICE)
                preds.append(model(img).max(1)[1].cpu()); labels.append(lbl.cpu())
        preds=torch.cat(preds).numpy(); labels=torch.cat(labels).numpy()
        acc=float((preds==labels).mean())
        pc=[float((preds[labels==c]==c).mean()) if (labels==c).any() else float('nan') for c in range(NC)]
        accs.append(acc); perclass.append(pc); times.append(time.time()-ts)
        print(f"  seed {seed:2d}: test={acc*100:.2f}%  best_val={best_val*100:.2f}%  {times[-1]:.0f}s",flush=True)

    accs=np.array(accs)
    out={'protocol':'ResNet-18 ImageNet-pretrained, AdamW lr=3e-4, cosine, bs=32, 30ep, '
                    'grad-clip 1.0, best-val selection, SYNTHETIC-EXCLUDED train (1122 real), 15 seeds',
         'n_train_real':len(real_idx),'n_seeds':SEEDS,'epochs':EPOCHS,
         'mean':float(accs.mean()),'std':float(accs.std(ddof=1)),'sem':float(accs.std(ddof=1)/np.sqrt(SEEDS)),
         'accs':[round(float(a),6) for a in accs],
         'perclass_mean':[round(float(np.nanmean([p[c] for p in perclass])),4) for c in range(NC)],
         'mean_train_time_s':float(np.mean(times)),'device':str(DEVICE),
         'gpu':torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'cpu',
         'elapsed_s':round(time.time()-t0,1)}
    json.dump(out,open(os.path.join(RESULTS,'synth_excluded_resnet.json'),'w'),indent=2)
    print(f"[B] FINAL: {out['mean']*100:.2f}% +/- {out['std']*100:.2f} (n={SEEDS})  saved",flush=True)

if __name__=='__main__':
    main()
