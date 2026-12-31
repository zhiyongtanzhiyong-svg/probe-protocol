"""Same-recipe, split-varied control (separate "changed recipe" from "changed split" for the few-shot contrast).

The archived grouped few-shot rows (grouped_fewshot_canonical_20261213.json) use the
canonical single-config recipe on source-leaf-grouped folds; the archived image-level
few-shot rows use the matched 9-config search. The recipe therefore co-varies with the
split in the archived comparison. This control removes that confound: the IDENTICAL
canonical recipe and the IDENTICAL support-draw function (kshot_subset_idx, seed+500),
applied to the image-level train/validation/test pools instead of grouped folds, at
K=5 and K=10, 3 seeds, same optimizer/schedule/selection as the grouped archive.

The contrast that isolates the split axis is then:
  (fine-tuned arm - ResNet-18 arm) at the same K, canonical recipe on both splits,
i.e. grouped_fewshot_canonical_20261213.json vs this file's aggregates.

Residual difference that cannot be removed without new collection: the image-level fit
pool (1,295 images) and the grouped fit pools (~1,000 images) differ in size because the
grouped folds hold out whole source-leaf groups; the recipe, support function, seeds, and
selection rule are identical. GPU-required (ViT-L/14 fine-tuning); this machine is
CPU-only, so the script is provided for execution on a GPU host and only the non-training
wiring (support-index construction) is dry-run here.

Usage:
  python3 same_recipe_split_control_20261224.py --dry     # wiring check, CPU, no training
  python3 same_recipe_split_control_20261224.py           # full run (GPU host), K=5 then 10
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)

import resnet_grouped5fold_20261205 as R                      # noqa: E402
import grouped_fewshot_canonical_20261213 as G                # noqa: E402

OUT = os.path.join(REPO, "results", "same_recipe_split_control_20261224.json")
CKPT = os.path.join(REPO, "data", ".ckpt_same_recipe_split_control_20261224.json")

items = R.load_all()
counts = {s: sum(1 for it in items if it[2] == s) for s in ("train", "validation", "test")}
assert counts == {"train": 1295, "validation": 138, "test": 138}, counts
fold = [{
    "fit": [i for i, it in enumerate(items) if it[2] == "train"],
    "val": [i for i, it in enumerate(items) if it[2] == "validation"],
    "test": [i for i, it in enumerate(items) if it[2] == "test"],
}]
G.make_fold_split = lambda: (items, fold)

fit_labels = np.array([G.CLASS_TO_IDX[it[1]] for it in items if it[2] == "train"])
for K in (5, 10):
    idx = np.sort(G.kshot_subset_idx(fit_labels, K, 0 + G.SEED_OFFSET))
    assert len(idx) == K * 16, (K, len(idx))
    print(f"K={K}: support draw OK ({len(idx)} images, {len(set(fit_labels[idx]))} classes)")

if "--dry" in sys.argv:
    print("dry run OK (no training executed)")
    sys.exit(0)

for k in (5, 10):
    sys.argv = ["same_recipe_split_control_20261224.py", "--k", str(k), "--which", "all",
                "--seeds", "3", "--out", OUT, "--ckpt", CKPT]
    G.main()

# G.main() writes purpose/protocol strings describing the grouped design; correct them
# so the archive is self-describing.
out = json.load(open(OUT))
out["purpose"] = ("same-recipe, split-varied control for the few-shot contrast: "
                  "canonical K-shot recipe and support draw applied to the "
                  "IMAGE-LEVEL split; paired against grouped_fewshot_canonical_20261213.json "
                  "(same recipe on grouped folds) to isolate the split axis")
out["protocol"]["folds"] = ("image-level TPDD train/validation/test (1295/138/138) as a single "
                            "fold; support draw kshot_subset_idx(fit_labels, K, seed+500), same "
                            "function/offset as the grouped archive")
out["control_pairing"] = ("contrast (CLIP arm - resnet18 arm) at each K under the identical "
                          "canonical recipe on both splits: this file (image-level) vs "
                          "grouped_fewshot_canonical_20261213.json (grouped)")
json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)
print(f"saved {OUT} at {time.strftime('%Y-%m-%d %H:%M:%S')}")