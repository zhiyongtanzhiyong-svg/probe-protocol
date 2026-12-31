"""Formal analysis of the grouped HPO runs (user task 1, 2026-12-24).

For each checkpoint arm (laion2b done; dfn_clip pending its run):
  - per-fold winner config + whether the winner sits on a grid boundary
    (LR grid {5e-6, 2e-5, 5e-5}; epoch grid {30, 100, 300});
  - stage-2 test mean +/- sd per fold and overall;
  - per-fold paired delta vs the canonical 30-epoch grouped recipe
    (results/grouped_finetune_clip_canonical_20261205.json, best_test per fold);
    sign counts + mean delta, disclosed as descriptive over 5 correlated folds
    (not powered inference);
  - overall HPO-mean vs canonical-mean comparison.
Reads results/grouped_hpo_clip_{laion,dfn}_20261215.json when present; missing
arms are reported as pending. Writes results/grouped_hpo_formal_analysis_20261224.json.
"""
import os, json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LR_GRID = [5e-6, 2e-5, 5e-5]
EP_GRID = [30, 100, 300]

canon = json.load(open(os.path.join(ROOT, "results", "grouped_finetune_clip_canonical_20261205.json")))
canon_folds = {a: {f["fold"]: f["best_test"] for f, i in
                   [(ff, ii) for ii, ff in enumerate(v["folds"])]}
               for a, v in canon["arms"].items()}

out = {"date": "2026-12-24", "grid": {"lr": LR_GRID, "ep": EP_GRID}, "arms": {}}
for arm, fname in [("laion2b", "grouped_hpo_clip_laion_20261215.json"),
                   ("dfn_clip", "grouped_hpo_clip_dfn_20261215.json")]:
    path = os.path.join(ROOT, "results", fname)
    if not os.path.exists(path):
        out["arms"][arm] = "pending (run not finished)"
        print(f"{arm}: pending")
        continue
    d = json.load(open(path))
    folds = d["folds"]
    rec = {"per_fold": [], "summary": d.get("summary")}
    deltas = []
    for f in folds:
        cfg = f["best_config"]
        lr = float(cfg.split("lr=")[1].split(",")[0]); ep = int(cfg.split("ep=")[1])
        lr_b = lr in (LR_GRID[0], LR_GRID[-1]); ep_b = ep in (EP_GRID[0], EP_GRID[-1])
        c = canon_folds[arm][f["fold"]]
        dl = f["stage2_mean_test"] - c
        deltas.append(dl)
        rec["per_fold"].append({"fold": f["fold"], "winner": cfg,
                                "lr_boundary": lr_b, "ep_boundary": ep_b,
                                "interior": not (lr_b or ep_b),
                                "stage2_mean_test": round(f["stage2_mean_test"], 4),
                                "canonical_best_test": round(c, 4),
                                "delta_pp": round(dl * 100, 2)})
    rec["mean_delta_vs_canonical_pp"] = round(float(sum(deltas) / len(deltas)) * 100, 2)
    rec["n_folds_hpo_ahead"] = int(sum(1 for x in deltas if x > 0))
    rec["boundary_summary"] = {
        "lr_boundary_folds": sum(1 for r in rec["per_fold"] if r["lr_boundary"]),
        "ep_boundary_folds": sum(1 for r in rec["per_fold"] if r["ep_boundary"]),
        "fully_interior_folds": sum(1 for r in rec["per_fold"] if r["interior"])}
    out["arms"][arm] = rec
    print(f"== {arm}")
    for r in rec["per_fold"]:
        print("  fold", r["fold"], r["winner"], "interior" if r["interior"] else
              f"boundary(lr={r['lr_boundary']},ep={r['ep_boundary']})",
              f"stage2={r['stage2_mean_test']*100:.1f} canon={r['canonical_best_test']*100:.1f} "
              f"delta={r['delta_pp']:+.1f}")
    print("  mean delta vs canonical:", rec["mean_delta_vs_canonical_pp"], "pp; ahead in",
          rec["n_folds_hpo_ahead"], "of", len(deltas), "folds; boundaries:", rec["boundary_summary"])
    print("  summary:", d.get("summary"))

json.dump(out, open(os.path.join(ROOT, "results", "grouped_hpo_formal_analysis_20261224.json"), "w"), indent=1)
print("saved results/grouped_hpo_formal_analysis_20261224.json")