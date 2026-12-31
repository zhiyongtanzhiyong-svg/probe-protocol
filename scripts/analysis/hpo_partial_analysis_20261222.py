#!/usr/bin/env python3
"""Partial (directional) analysis of the in-flight Wave 3 grouped CLIP HPO.

Status: 2026-12-22, ~75% done (DFN 154/210, LAION 160/210 as of 09:25).
This is NOT the preregistered decision-rule analysis — it is a status read-off
of completed cells only. The formal analysis (all 5 folds complete, fold-level
stats + winner boundary check) will be re-run on the final output JSON.

Inputs (checkpoint files, resumable, written per completed cell):
  data/.ckpt_grouped_hpo_clip_20261213_gpu0.json  (dfn_clip)
  data/.ckpt_grouped_hpo_clip_20261213_gpu1.json  (laion2b)

Protocol (see scripts/experiments/grouped_hpo_clip_20261213.py + AMENDMENT A3):
  grid = 3 LR [5e-6, 2e-5, 5e-5] x 3 max-epoch [30, 100, 300];
  stage-1: 9 configs x 3 seeds, selected per fold by mean best-VALIDATION;
  stage-2: per-fold winner x 15 seeds; reported fold value = mean stage-2 test.

Output: results/hpo_partial_analysis_20261222.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CKPT = {
    "dfn_clip": REPO / "data/.ckpt_grouped_hpo_clip_20261213_gpu0.json",
    "laion2b": REPO / "data/.ckpt_grouped_hpo_clip_20261213_gpu1.json",
}
OUT = REPO / "results/hpo_partial_analysis_20261222.json"
S1_SEEDS = 3
S2_SEEDS = 15
LR_GRID = [5e-6, 2e-5, 5e-5]
EP_GRID = [30, 100, 300]


def cfg_from_key(key):
    # key: '<arm>|fold<n>|s1|lr=5e-6,ep=30|seed0'
    parts = key.split("|")
    lr_ep = parts[3]
    lr, ep = lr_ep.split(",")
    return float(lr.split("=")[1]), int(ep.split("=")[1])


def analyze_arm(name, path):
    completed = json.loads(path.read_text())["completed"]
    folds = {}
    for k, v in completed.items():
        arm, fold, stage, cfg, seed = k.split("|")
        assert arm == name, f"unexpected arm {arm} in {path.name}"
        f = folds.setdefault(fold, {"s1": {}, "s2": []})
        if stage == "s1":
            lr, ep = cfg_from_key(k)
            f["s1"].setdefault((lr, ep), []).append(v)
        else:
            f["s2"].append(v)

    per_fold = {}
    for fold in sorted(folds):
        f = folds[fold]
        s1 = f["s1"]
        # stage-1 complete iff 9 configs x 3 seeds
        s1_complete = all(len(v) == S1_SEEDS for v in s1.values()) and len(s1) == 9
        winner = None
        scores = {}
        if s1_complete:
            for cfg, cells in s1.items():
                scores[f"lr={cfg[0]:.0e},ep={cfg[1]}"] = float(np.mean([c["best_val"] for c in cells]))
            winner = max(scores, key=scores.get)
        s2n = len(f["s2"])
        rec = {
            "stage1_cells": sum(len(v) for v in s1.values()),
            "stage1_complete": s1_complete,
            "stage1_scores_mean_bestval_pct": {k: round(100 * v, 2) for k, v in sorted(scores.items())} if s1_complete else None,
            "winner_cfg": winner,
            "winner_boundary": (
                None
                if winner is None
                else {
                    "lr_at_low_edge": float(winner.split(",")[0].split("=")[1]) <= LR_GRID[0] * 1.001,
                    "lr_at_high_edge": float(winner.split(",")[0].split("=")[1]) >= LR_GRID[-1] * 0.999,
                    "ep_at_low_edge": int(winner.split(",")[1].split("=")[1]) <= EP_GRID[0],
                    "ep_at_high_edge": int(winner.split(",")[1].split("=")[1]) >= EP_GRID[-1],
                }
            ),
            "stage2_n_seeds": s2n,
            "stage2_complete": s2n == S2_SEEDS,
            "stage2_mean_test_pct": round(100 * np.mean([c["test"] for c in f["s2"]]), 2) if s2n else None,
            "stage2_sd_test_pct": round(100 * np.std([c["test"] for c in f["s2"]], ddof=1), 2) if s2n >= 2 else None,
            "stage2_partial_note": "PARTIAL (directional only)" if 0 < s2n < S2_SEEDS else None,
        }
        per_fold[fold] = rec
    return per_fold


def main():
    arms = {}
    for name, path in CKPT.items():
        arms[name] = analyze_arm(name, path)
        done = sum(1 for f in arms[name].values() if f["stage2_complete"])
        partial = [k for k, v in arms[name].items() if 0 < v["stage2_n_seeds"] < S2_SEEDS]
        print(f"\n=== {name} ===  folds stage-2 complete: {done}/5 | partial: {partial}")
        for fold, r in arms[name].items():
            if r["winner_cfg"]:
                print(
                    f"  {fold}: winner {r['winner_cfg']} | s2 {r['stage2_n_seeds']}/15"
                    + (f" mean {r['stage2_mean_test_pct']}% ± {r['stage2_sd_test_pct']}%" if r["stage2_mean_test_pct"] is not None else "")
                    + ("  [PARTIAL]" if r["stage2_partial_note"] else "")
                )
            else:
                print(f"  {fold}: stage1 {r['stage1_cells']}/27 (incomplete)")

    # anchors (finished, committed results)
    canon = json.loads((REPO / "results/grouped_finetune_clip_canonical_20261205.json").read_text())
    resnet = json.loads((REPO / "results/resnet_grouped5fold_20261205.json").read_text())
    anchor = {"canonical_recipe": canon.get("arms"), "resnet18_grouped_hpo_summary": resnet.get("summary")}

    # per-arm means over stage-2-complete folds only (directional)
    summary = {}
    for name, folds in arms.items():
        vals = [f["stage2_mean_test_pct"] for f in folds.values() if f["stage2_complete"]]
        if len(vals) >= 2:
            summary[name] = {
                "n_complete_folds": len(vals),
                "mean_of_fold_means_pct": round(float(np.mean(vals)), 2),
                "sd_of_fold_means_pct": round(float(np.std(vals, ddof=1)), 2),
                "folds": sorted(folds),
                "note": "DIRECTIONAL PARTIAL ANALYSIS — not the preregistered decision rule; "
                        "formal analysis runs on 5/5 folds complete",
            }
            print(f"\n{name}: {len(vals)}/5 folds complete → mean of fold means = "
                  f"{summary[name]['mean_of_fold_means_pct']}% ± {summary[name]['sd_of_fold_means_pct']}%")

    out = {
        "date": "2026-12-22",
        "status": "PARTIAL / DIRECTIONAL ONLY (experiments still running)",
        "protocol": "9-config grid, stage-1 val-only selection (3 seeds), stage-2 winner x15 seeds; "
                    "see scripts/experiments/grouped_hpo_clip_20261213.py + AMENDMENT A3 (patience=30)",
        "arms": arms,
        "anchors": anchor,
        "summary": summary,
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
