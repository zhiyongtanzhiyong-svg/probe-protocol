"""P0 archive check.
Integrates the two archived manifests into one per-fold / per-class audit:
  - grouped5fold_manifest_20261205.json: per-fold file & group counts (fit/val/test);
  - grouped_split_manifest.json: grouping method, image-level split leak census;
  - group_sizes keys: per-class independent source-group counts, IMG_1624 case.
Writes results/grouped_manifest_audit_20261224.json.
"""
import json, collections, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
man = json.load(open(os.path.join(ROOT, "data", "grouped5fold_manifest_20261205.json")))
split = json.load(open(os.path.join(ROOT, "data", "grouped_split_manifest.json")))
gs = man["group_sizes"]

cls_groups = collections.Counter()
for k in gs:
    cls = eval(k)[0] if isinstance(k, str) and k.startswith("(") else k[0]
    cls_groups[cls] += 1
short = {c: n for c, n in sorted(cls_groups.items()) if n < 5}

img1624 = {k: gs[k] for k in gs if "1624" in str(k)}

out = {
    "grouping_method": split.get("method"),
    "n_groups_grouped5fold": man["n_groups"],
    "per_fold": {f: {k: v for k, v in d.items()} for f, d in man["fold_assignments"].items()},
    "per_class_independent_groups": dict(sorted(cls_groups.items())),
    "classes_with_fewer_than_5_groups": short,
    "IMG_1624_groups": img1624,
    "image_level_split": {
        "counts": split.get("current_split_counts"),
        "leaked_groups": split.get("current_leaked_groups"),
        "leaked_examples": split.get("current_leaked_examples"),
    },
    "other_split_keys": {k: split[k] for k in split if k not in
                         ("method", "n_images", "n_groups", "current_split_counts",
                          "current_leaked_groups", "current_leaked_examples")},
}
txt = json.dumps(out, indent=1)
print(txt[:4000])
json.dump(out, open(os.path.join(ROOT, "results", "grouped_manifest_audit_20261224.json"), "w"), indent=1)
print("saved results/grouped_manifest_audit_20261224.json")