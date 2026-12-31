#!/usr/bin/env python3
"""Two-task read of the viral tier.

Task A: naming the specific viral species (pred == true viral class).
Task B: review triggering -- alert rule = top-1 in {CMV, PVY, TMV, TSWV}.
  - triggered / missed among the 33 viral test images
  - false alarms among the 105 non-viral test images (per-image verification
    of the 0/105, 1/105 counts, incl. the class pair of each false alarm)
Alert-cost-weighted task-B ranking across configurations under illustrative
weight scenarios (m = cost of a missed viral image, f = cost of a false
alarm): m:f = 3:1, 1:1, 1:3.  The scenarios are an illustrative sensitivity
over the archived counts, not a fitted cost model.

Inputs (archived, read-only):
  results/canonical_fig_artifacts.json
    clip/linear_C1.preds, clip/linear_bestC.preds, resnet/seed0.preds (list[138])
    clip/test_labels (list[138], class indices)
Class order: identical to scripts/analysis/viral_error_decomposition_20261227.py
(alphabetical 16-class TPDD order); viral indices {cmv=3, pvy=9, tmv=12, tswv=13}.

Pure stdlib (json only) -- no ML libraries, environment-independent arithmetic
over archived predictions.  Output: results/viral_two_task_metrics_20261229.json
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN_PATH = os.path.join(ROOT, "results", "canonical_fig_artifacts.json")
OUT_PATH = os.path.join(ROOT, "results", "viral_two_task_metrics_20261229.json")

CLASSES = ['anthracnose', 'black_shank', 'brown_spot', 'cmv', 'frog_eye',
           'genetic_abnormality', 'healthy', 'nematodes', 'potato_tuber_moth',
           'pvy', 'sunscald', 'target_spot', 'tmv', 'tswv', 'weather_fleck',
           'wildfire']
VIRAL = ['cmv', 'pvy', 'tmv', 'tswv']
VIRAL_IDX = {CLASSES.index(c) for c in VIRAL}
# illustrative alert-cost scenarios (m:f) -- not a fitted model
SCENARIOS = {"3:1": (3, 1), "1:1": (1, 1), "1:3": (1, 3)}


def main():
    d = json.load(open(IN_PATH))
    y = d["clip"]["test_labels"]
    n = len(y)
    viral_i = [i for i in range(n) if y[i] in VIRAL_IDX]
    nonviral_i = [i for i in range(n) if y[i] not in VIRAL_IDX]
    assert n == 138 and len(viral_i) == 33 and len(nonviral_i) == 105, \
        f"unexpected test composition: n={n} viral={len(viral_i)}"

    configs = {
        "dfn_probe_C1": d["clip"]["linear_C1"]["preds"],
        "dfn_probe_bestC": d["clip"]["linear_bestC"]["preds"],
        "resnet18_finetuned_seed0": d["resnet"]["seed0"]["preds"],
    }

    out = {}
    for name, p in configs.items():
        assert len(p) == n
        a_named = sum(1 for i in viral_i if p[i] == y[i])            # task A
        triggered = sum(1 for i in viral_i if p[i] in VIRAL_IDX)     # task B on viral
        missed = len(viral_i) - triggered
        false_alarms = [{"test_idx": i,
                         "true_class": CLASSES[y[i]],
                         "pred_class": CLASSES[p[i]]}
                        for i in nonviral_i if p[i] in VIRAL_IDX]
        out[name] = {
            "task_A_named_specific_viral": a_named,
            "task_A_denominator": len(viral_i),
            "task_B_triggered_on_viral": triggered,
            "task_B_missed": missed,
            "task_B_false_alarms": len(false_alarms),
            "task_B_false_alarm_denominator": len(nonviral_i),
            "false_alarm_images": false_alarms,
        }

    # per-scenario cost units and configuration ranking (best -> worst)
    scenario_costs = {}
    scenario_ranking = {}
    for label, (m, f) in SCENARIOS.items():
        costs = {name: r["task_B_missed"] * m + r["task_B_false_alarms"] * f
                 for name, r in out.items()}
        scenario_costs[label] = {"m": m, "f": f, "cost_units_by_config": costs}
        scenario_ranking[label] = sorted(costs, key=costs.get)

    result = {
        "date": "2026-12-29",
        "purpose": ("Two-task read of the viral tier (specific-species naming vs "
                    "review triggering) + illustrative alert-cost-weighted ranking; "
                    "exact recomputation from archived per-image predictions "
                    ""),
        "inputs": {"preds": "results/canonical_fig_artifacts.json "
                            "(clip/linear_C1, clip/linear_bestC, resnet/seed0; "
                            "clip/test_labels)"},
        "class_order_source": "scripts/analysis/viral_error_decomposition_20261227.py",
        "alert_rule": "top-1 in {cmv, pvy, tmv, tswv}",
        "test_n": n,
        "viral_n": len(viral_i),
        "nonviral_n": len(nonviral_i),
        "note_resnet": ("ResNet-18 uses the archived seed-0 representative "
                        "predictions (per-image predictions for all 15 seeds are "
                        "not archived); probes are deterministic single fits."),
        "note_costs": ("m = cost of a missed viral image, f = cost of a false "
                       "alarm; scenarios 3:1 / 1:1 / 1:3 are an illustrative "
                       "sensitivity over the archived counts, not a fitted cost "
                       "model."),
        "configs": out,
        "scenario_cost_units": scenario_costs,
        "scenario_ranking_best_to_worst": scenario_ranking,
    }
    with open(OUT_PATH, "w") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"wrote {OUT_PATH}")
    for name, r in out.items():
        fa = r["false_alarm_images"]
        fa_s = ", ".join(f"{a['true_class']}->{a['pred_class']}(idx {a['test_idx']})"
                         for a in fa) or "none"
        print(f"  {name}: A={r['task_A_named_specific_viral']}/33 "
              f"trig={r['task_B_triggered_on_viral']} miss={r['task_B_missed']} "
              f"fa={r['task_B_false_alarms']}/105 [{fa_s}]")
    for label in SCENARIOS:
        units = scenario_costs[label]["cost_units_by_config"]
        print(f"  scenario {label}: {units} -> best-to-worst "
              f"{scenario_ranking[label]}")


if __name__ == "__main__":
    main()