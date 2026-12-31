"""Viral error-mode decomposition + viral-tier reversal arithmetic.

Two outputs, both derived ONLY from archived per-image predictions / per-class recalls:

(1) Error-mode decomposition: "report true-abnormal->healthy,
    abnormal->other-abnormal, healthy->abnormal separately". For the deterministic
    frozen probes (C=1, best-C) and a representative fine-tuned ResNet-18 (seed 0,
    labelled as such), counts on the 138-image test set:
      A: true non-healthy -> predicted healthy   (the dangerous mode: a confident
         misdiagnosis as healthy produces no viral alert at all)
      B: true non-healthy -> predicted another non-healthy (abnormal->other abnormal)
      C: true healthy -> predicted non-healthy   (healthy->abnormal)
    plus the viral-specific subset: true viral -> predicted healthy.

(2) Viral-tier mean-recall reversal arithmetic backing Highlights item 5: with the
    single TSWV test image included vs excluded, the mean recall over the four viral
    classes (CMV, PVY, TMV, TSWV) for the best-C DFN probe vs fine-tuned ResNet-18
    (15-seed mean per-class recalls), confirming the ranking flips only at best-C.

Inputs (archived):
  results/canonical_fig_artifacts.json -> clip/linear_C1/preds, clip/linear_bestC/preds,
                                          resnet/seed0/preds, clip/test_labels,
                                          resnet/perclass_mean (Table 13 ResNet column)
Output: results/viral_error_decomposition_20261227.json
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(RESULTS, 'viral_error_decomposition_20261227.json')

CLASSES = ['anthracnose', 'black_shank', 'brown_spot', 'cmv', 'frog_eye', 'genetic_abnormality',
           'healthy', 'nematodes', 'potato_tuber_moth', 'pvy', 'sunscald', 'target_spot',
           'tmv', 'tswv', 'weather_fleck', 'wildfire']
IDX = {c: i for i, c in enumerate(CLASSES)}
VIRAL = ['cmv', 'pvy', 'tmv', 'tswv']
VIRAL_IDX = {IDX[c] for c in VIRAL}
HEALTHY = IDX['healthy']


def decompose(preds, labels):
    """A: true non-healthy -> predicted healthy (confident misdiagnosis, no alert).
    B: true non-healthy -> predicted a DIFFERENT non-healthy (wrong disorder).
    C: true healthy -> predicted non-healthy.
    Correct predictions are never counted in A/B/C."""
    A = B = C = 0
    viral_to_healthy = 0
    viral_to_other = 0
    viral_total = 0
    healthy_total = 0
    for p, y in zip(preds, labels):
        p, y = int(p), int(y)
        if y == HEALTHY:
            healthy_total += 1
            if p != HEALTHY:
                C += 1
        else:
            is_viral = y in VIRAL_IDX
            if is_viral:
                viral_total += 1
            if p == HEALTHY:
                A += 1
                if is_viral:
                    viral_to_healthy += 1
            elif p != y:
                B += 1
                if is_viral:
                    viral_to_other += 1
    return {
        'true_nonhealthy_to_healthy': A,
        'true_nonhealthy_to_other_nonhealthy': B,
        'true_healthy_to_nonhealthy': C,
        'true_viral_to_healthy': viral_to_healthy,
        'true_viral_to_other_disorder': viral_to_other,
        'true_viral_total': viral_total,
        'true_healthy_total': healthy_total,
    }


def main():
    d = json.load(open(os.path.join(RESULTS, 'canonical_fig_artifacts.json')))
    labels = list(d['clip']['test_labels'])
    assert len(labels) == 138

    models = {
        'dfn_probe_C1': d['clip']['linear_C1']['preds'],
        'dfn_probe_bestC': d['clip']['linear_bestC']['preds'],
        'resnet18_finetuned_seed0': d['resnet']['seed0']['preds'],
    }
    decomposition = {}
    for name, preds in models.items():
        assert len(preds) == 138, f"{name}: {len(preds)} preds"
        decomposition[name] = decompose(preds, labels)

    # ---- viral-tier reversal arithmetic (Table 13 values; best-C from per-image preds,
    #      ResNet 15-seed mean per-class recalls from the archive) ----
    def per_class_recall(preds, labels):
        rec = {}
        for c in CLASSES:
            idx = IDX[c]
            tot = sum(1 for y in labels if int(y) == idx)
            cor = sum(1 for p, y in zip(preds, labels) if int(p) == idx and int(y) == idx)
            rec[c] = 100.0 * cor / tot if tot else None
        return rec

    bestc_rec = per_class_recall(models['dfn_probe_bestC'], labels)
    rn_rec = {c: v * 100.0 for c, v in zip(CLASSES, d['resnet']['perclass_mean'])}

    def viral_mean(rec, exclude_tswv=False):
        cs = [c for c in VIRAL if not (exclude_tswv and c == 'tswv')]
        return sum(rec[c] for c in cs) / len(cs)

    reversal = {
        'bestC_DFN_probe_viral_per_class': {c: round(bestc_rec[c], 1) for c in VIRAL},
        'resnet18_15seed_viral_per_class': {c: round(rn_rec[c], 1) for c in VIRAL},
        'with_TSWV': {'bestC_DFN': round(viral_mean(bestc_rec), 2),
                      'resnet18': round(viral_mean(rn_rec), 2)},
        'without_TSWV': {'bestC_DFN': round(viral_mean(bestc_rec, True), 2),
                         'resnet18': round(viral_mean(rn_rec, True), 2)},
    }
    reversal['ranking_flips_with_TSWV_removal'] = (
        reversal['with_TSWV']['bestC_DFN'] < reversal['with_TSWV']['resnet18']
        and reversal['without_TSWV']['bestC_DFN'] > reversal['without_TSWV']['resnet18'])

    # sanity: C=1 has no flip (viral mean with/without TSWV both below ResNet)
    c1_rec = per_class_recall(models['dfn_probe_C1'], labels)
    reversal['C1_probe_check'] = {
        'with_TSWV': round(viral_mean(c1_rec), 2),
        'without_TSWV': round(viral_mean(c1_rec, True), 2),
        'resnet18': round(viral_mean(rn_rec), 2),
        'flips': (viral_mean(c1_rec) < viral_mean(rn_rec)
                  and viral_mean(c1_rec, True) > viral_mean(rn_rec, True)),
    }

    out = {
        'date': '2026-12-27',
        'purpose': 'Viral error-mode decomposition + Highlights-5 viral-tier '
                   'reversal arithmetic, from archived per-image predictions and '
                   'per-class recalls only.',
        'script': 'scripts/analysis/viral_error_decomposition_20261227.py',
        'inputs': {
            'preds': 'results/canonical_fig_artifacts.json (clip/linear_C1, clip/linear_bestC, '
                     'resnet/seed0; clip/test_labels)',
            'resnet_perclass': 'results/canonical_fig_artifacts.json resnet/perclass_mean '
                               '(15-seed mean; Table 13 ResNet column)',
        },
        'note_resnet': 'ResNet-18 decomposition uses the archived seed-0 representative '
                       'predictions (per-image predictions for all 15 seeds are not archived); '
                       'the probes are deterministic single fits.',
        'test_n': 138,
        'decomposition': decomposition,
        'viral_tier_reversal': reversal,
    }
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print(f"Wrote {OUT}")


if __name__ == '__main__':
    main()
