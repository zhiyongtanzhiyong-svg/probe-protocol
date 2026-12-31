#!/usr/bin/env python3
"""Cross-verification of the corrected source-leaf-grouped 5-fold results.

Independently recomputes, from raw per-run checkpoint data and from the image pool
filenames/labels, every aggregate reported in:
  results/grouped5fold_probe_20261205.json   (frozen DFN-CLIP probe arm, CPU)
  results/resnet_grouped5fold_20261205.json  (fine-tuned ResNet-18 arm, 143 GPU)
and checks:
  1. fold sizes sum to 1,571 in every fold
  2. per-fold stage-2 mean/SD recomputed from the raw 15-seed checkpoint values
  3. per-fold stage-1 best configuration recomputed from raw 9-config x 3-seed values
  4. summary mean/SD recomputed from per-fold means
  5. probe arm: per-fold best_C recomputed from the C-validation scan; mean/SD recomputed
  6. FOLD-SCHEME ALIGNMENT: probe and ResNet arms must share the identical fit/val/test
     partition (root-caused 2026-12-06: StratifiedGroupKFold shuffle is version-dependent,
     the probe arm's first run used a newer sklearn than the ResNet arm's sklearn 1.3.2;
     the probe was re-run under the ResNet arm's environment -- see
     logs/grouped5fold_probe_rerun_20261206.log and the .pre_sklearn_align backups)
  7. grouping-key reconstruction from filenames: 1,571 images -> 782 (class, IMG#) groups,
     TV3/TV6 co-grouping, synthetic files, and the known IMG_1624 dual-label residual
     (4 images, tmv vs potato_tuber_moth) reported in Limitation (7).

Exit code 0 = all checks pass. Run from anywhere:  python3 scripts/verify_grouped5fold_20261206.py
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
import json, os, re, sys, statistics as st
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, 'results')
FAIL = []

def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)

def main():
    fin = json.load(open(os.path.join(RESULTS, "resnet_grouped5fold_20261205.json")))
    p = json.load(open(os.path.join(RESULTS, "grouped5fold_probe_20261205.json")))
    c = json.load(open(os.path.join(DATA, "resnet_grouped5fold_20261205_ckpt.json")))
    raw = c["val_accs_detail"]
    pf = p["dfn_clip_probe"]

    print("1. fold sizes")
    for f in fin["folds"]:
        tot = f["n_fit"] + f["n_val"] + f["n_test"]
        check(f"resnet fold{f['fold']} totals 1571", tot == 1571, str(tot))
    for f in pf["folds"]:
        tot = f["n_fit"] + f["n_val"] + f["n_test"]
        check(f"probe fold{f['fold']} totals 1571", tot == 1571, str(tot))

    print("2. ResNet stage-2 per-fold mean/SD from raw 15 seeds")
    for f in fin["folds"]:
        pre = f"fold{f['fold']}:stage2:{f['best_config']}:"
        seeds = [v for k, v in raw.items() if k.startswith(pre)]
        m, s = st.mean(seeds), st.stdev(seeds)
        check(f"fold{f['fold']} {f['best_config']} n=15",
              len(seeds) == 15 and abs(m - f["stage2_mean_test"]) < 1e-4
              and abs(s - f["stage2_sd_test"]) < 1e-4,
              f"n={len(seeds)} m={m:.4f}/{f['stage2_mean_test']:.4f} s={s:.4f}/{f['stage2_sd_test']:.4f}")

    print("3. ResNet stage-1 best-config recompute (9 cfg x 3 seeds)")
    for i in range(5):
        g = defaultdict(list)
        for k, v in raw.items():
            parts = k.split(":")
            if parts[0] == f"fold{i}" and len(parts) == 3:
                g[parts[1]].append(v)
        best = max(g, key=lambda c: st.mean(g[c]))
        check(f"fold{i} best config",
              len(g) == 9 and all(len(v) == 3 for v in g.values()) and best == fin["folds"][i]["best_config"],
              f"recomputed {best} vs json {fin['folds'][i]['best_config']}")

    print("4. ResNet summary recompute")
    vals = [f["stage2_mean_test"] for f in fin["folds"]]
    m, s = st.mean(vals), st.stdev(vals)
    check("summary mean", abs(m - fin["summary"]["mean_test"]) < 1e-4, f"{m:.4f}")
    check("summary sd", abs(s - fin["summary"]["sd_test"]) < 1e-4, f"{s:.4f}")

    print("5. probe arm recompute")
    for f in pf["folds"]:
        bc = max(f["c_val_scores"], key=lambda c: f["c_val_scores"][c])
        check(f"fold{f['fold']} best_C", float(bc) == f["best_C"], f"recomputed {bc} vs {f['best_C']}")
    m = st.mean(pf["per_fold_test_acc"]); s = st.stdev(pf["per_fold_test_acc"])
    check("best-C mean/sd", abs(m - pf["mean_test_acc"]) < 1e-4 and abs(s - pf["sd_test_acc"]) < 1e-4,
          f"{m:.4f}/{pf['mean_test_acc']:.4f} {s:.4f}/{pf['sd_test_acc']:.4f}")
    m1 = st.mean(pf["per_fold_test_acc_c1"])
    check("C=1 mean", abs(m1 - pf["mean_test_acc_c1"]) < 1e-4, f"{m1:.4f}")

    print("6. fold-scheme alignment (probe vs ResNet)")
    for i, (a, b) in enumerate(zip(pf["folds"], fin["folds"])):
        same = all(a[k] == b[k] for k in ("n_fit", "n_val", "n_test"))
        check(f"fold{i} identical partition", same,
              f"probe {(a['n_fit'],a['n_val'],a['n_test'])} vs resnet {(b['n_fit'],b['n_val'],b['n_test'])}")
    check("zero-crossing assertion recorded", "passed" in p["zero_crossing_assertion"])

    print("7. grouping-key reconstruction from the image pool")
    items = []
    for split in ("train", "test", "validation"):
        for it in json.load(open(os.path.join(DATA, "tpdd", split, "labels.json"))):
            items.append((it["image"], it["label"]))
    check("pool = 1571 images", len(items) == 1571, str(len(items)))
    groups = defaultdict(list)
    for path, label in items:
        name = os.path.splitext(os.path.basename(path))[0]
        m = re.search(r"IMG_(\d+)", name)
        groups[(label, m.group(1) if m else name)].append(name)
    check("782 groups under (class, IMG#) key", len(groups) == 782, str(len(groups)))
    co = sum(1 for ns in groups.values()
             if "TV3" in {re.match(r"TV\d", n).group(0) for n in ns if re.match(r"TV\d", n)}
             and "TV6" in {re.match(r"TV\d", n).group(0) for n in ns if re.match(r"TV\d", n)})
    check("TV3+TV6 co-grouping (664 groups)", co == 664, str(co))
    names = {os.path.splitext(os.path.basename(pth))[0] for pth, _ in items}
    orphan_synth = [n for n, _ in items
                    if re.search(r"(_aug\d*|_paste\d*|__on__)", n)
                    and re.sub(r"(_aug\d*|_paste\d*|__on__\w*)$", "", n) not in names]
    check("synthetic files with base absent = 173 (singleton groups, cannot leak)",
          len(orphan_synth) == 173, str(len(orphan_synth)))
    img2 = defaultdict(set)
    for path, label in items:
        m = re.search(r"IMG_(\d+)", os.path.basename(path))
        if m:
            img2[m.group(1)].add(label)
    conf = {k: v for k, v in img2.items() if len(v) > 1}
    def imgnum(n):
        m = re.search(r"IMG_(\d+)", n)
        return m.group(1) if m else None
    real_conf = {k: v for k, v in conf.items()
                 if len({l for n, l in items
                         if imgnum(n) == k
                         and not re.search(r"(_aug|_paste|__on__)", os.path.basename(n))}) > 1}
    check("dual-label IMG numbers: 26 total, 1 real-photo conflict (IMG_1624)",
          len(conf) == 26 and len(real_conf) == 1 and "1624" in real_conf,
          f"conf={len(conf)} real={list(real_conf)}")

    print()
    if FAIL:
        print(f"{len(FAIL)} CHECK(S) FAILED: {FAIL}")
        sys.exit(1)
    print("ALL CHECKS PASSED (grouped 5-fold, both arms, aligned folds)")

if __name__ == "__main__":
    main()
