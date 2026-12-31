"""B-path: full-data frozen-probe re-fit on SYNTHETIC-EXCLUDED train set.

Only change vs canonical_protocol.py: train rows reduced from 1295 to the 1122
real (non _aug/_paste/__on__) images. Test set unchanged (138). C selected on a
20% stratified split of the REAL train pool (seed 42), refit on 100% real train,
evaluated once on the 138 test images. Both checkpoints, same as canonical.
Pure CPU on cached features. Output: results/synth_excluded_probe.json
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
import os, json, re, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
SYN = re.compile(r"(_aug\d+|_paste\d+|__on__)", re.I)
C_GRID = [0.01,0.1,1.0,3.0,10.0,30.0,100.0,300.0,1000.0,3000.0]

lab = json.load(open(os.path.join(DATA,'tpdd/train/labels.json')))
real_mask = np.array([not SYN.search(it['image']) for it in lab])

STORE = {
 'dfn_clip': ('canonical_clip_features_dfn.npz','train','train_y','test','test_y'),
 'laion2b':  ('laion_clip_features_clean.npz','Xtr','ytr','Xte','yte'),
}
out = {'protocol':'synthetic-excluded full-data frozen probe',
       'n_train_real':int(real_mask.sum()),'n_train_all':len(lab),'n_test':138,
       'c_grid':C_GRID,'mask_definition':'not (_aug|_paste|__on__) in filename'}

for ck,(fn,trk,tr_y,te_k,te_y) in STORE.items():
    z=np.load(os.path.join(DATA,fn))
    tr,tr_y,te,te_y=z[trk],z[tr_y],z[te_k],z[te_y]
    assert len(tr)==len(real_mask)
    tr,tr_y=tr[real_mask],tr_y[real_mask]
    idx_sub,idx_val=train_test_split(np.arange(len(tr_y)),test_size=0.2,random_state=42,stratify=tr_y)
    val_accs={}
    for C in C_GRID:
        lr=LogisticRegression(C=C,max_iter=5000,random_state=42).fit(tr[idx_sub],tr_y[idx_sub])
        val_accs[str(C)]=float((lr.predict(tr[idx_val])==tr_y[idx_val]).mean())
    bestC=max(val_accs,key=val_accs.get)
    lr1=LogisticRegression(C=1.0,max_iter=5000,random_state=42).fit(tr,tr_y)
    lrb=LogisticRegression(C=float(bestC),max_iter=5000,random_state=42).fit(tr,tr_y)
    acc1=float((lr1.predict(te)==te_y).mean())
    accb=float((lrb.predict(te)==te_y).mean())
    out[ck]={'C1_acc':round(acc1*100,2),'best_C':bestC,'bestC_acc':round(accb*100,2),
             'val_accs':{k:round(v,4) for k,v in val_accs.items()},
             'n_train_used':len(tr_y)}
    print(f"[{ck}] real-only: C1={acc1*100:.2f}%  bestC={bestC}->{accb*100:.2f}%  (n_real={len(tr_y)})")

json.dump(out,open(os.path.join(RESULTS,'synth_excluded_probe.json'),'w'),indent=2)
print('saved',os.path.join(RESULTS,'synth_excluded_probe.json'))
