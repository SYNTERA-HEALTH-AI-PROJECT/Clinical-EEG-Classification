#!/usr/bin/env python3
from pathlib import Path
import json, hashlib, datetime

OUT = Path("/content/drive/MyDrive/CLINICAL_EEG_REVISION_RESULTS/R00_ANALYSIS_PLAN")
OUT.mkdir(parents=True, exist_ok=True)

plan = {
    "plan_version": "1.0",
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "unit_of_analysis": "participant",
    "primary_split_design": {
        "outer_repeats": 10,
        "outer_folds": 5,
        "stratification": "diagnosis_x_sex_when_available",
        "model_seeds": [2026, 2027, 2028],
        "inner_folds_for_tuning": 4,
        "outer_test_rule": "never_used_for_checkpoint_or_hyperparameter_selection"
    },
    "leakage_protocols": [
        "random_window_split",
        "time_block_within_recording_with_boundary_purge",
        "participant_disjoint"
    ],
    "primary_metrics": [
        "accuracy",
        "balanced_accuracy",
        "auroc",
        "macro_f1",
        "brier_score",
        "expected_calibration_error"
    ],
    "uncertainty": {
        "participant_clustered_bootstrap_draws": 5000,
        "confidence_level": 0.95,
        "seed_sd_is_not_sampling_uncertainty": True
    },
    "paired_tests": {
        "accuracy": ["paired_participant_bootstrap", "mcnemar_when_applicable"],
        "auroc": ["paired_participant_bootstrap", "delong_when_applicable"],
        "repeated_cv": "nadeau_bengio_corrected_resampled_t_test",
        "multiplicity": "holm"
    },
    "permutation": {
        "draws": 1000,
        "rule": "permute_diagnosis_within_sex_strata"
    },
    "qc": {
        "equivalence_margin_accuracy_points": 3.0,
        "train_test_factorial": ["all_all", "all_strict", "strict_all", "strict_strict"],
        "threshold_pairs_uV": [
            {"peak_to_peak": 200, "jump": 100},
            {"peak_to_peak": 250, "jump": 125},
            {"peak_to_peak": 300, "jump": 150},
            {"peak_to_peak": 400, "jump": 200}
        ]
    },
    "quality_weighting": {
        "alphas": [0, 1, 2, 4],
        "selection_metric": "validation_brier_score",
        "tie_rule": "no_preference_for_alpha_zero"
    },
    "aseeg_public_source": {
        "zenodo_record": "10.5281/zenodo.18029536",
        "released_sampling_rate_hz": 128,
        "released_shape": [19, 38400],
        "duration_seconds": 300,
        "acquisition_sampling_rate_hz": 500,
        "raw_native_500hz_publicly_released": False,
        "official_preprocessing": [
            "4th_order_Butterworth_bandpass_1_45_Hz",
            "50_Hz_notch",
            "downsample_500_to_128_Hz",
            "no_ASR",
            "no_ICA",
            "no_automatic_bad_channel_removal_or_interpolation"
        ],
        "sampling_rate_ablation_policy": "Do not upsample the 128-Hz public release to 250/500 and call it a sampling-rate ablation. Native 500-Hz data are required for that experiment."
    },
    "terminology": {
        "use": "participant",
        "avoid_internal_phase_labels_in_manuscript": True
    }
}

json_path = OUT/"REVISION_ANALYSIS_PLAN.json"
json_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
sha = hashlib.sha256(json_path.read_bytes()).hexdigest()
(OUT/"REVISION_ANALYSIS_PLAN_SHA256.txt").write_text(sha+"\n", encoding="utf-8")

md = f"""# Revision analysis plan

**SHA256:** `{sha}`

## Primary evaluation unit
Participant.

## Repeated participant-level evaluation
- 10 repeated stratified outer partitions.
- 5 outer folds per repeat.
- Stratify by diagnosis × sex when available.
- Three model seeds per outer fold: 2026, 2027, 2028.
- Hyperparameters and checkpoint rules are selected without using the outer test participants.

## Leakage benchmark
The same model is evaluated under:
1. random window split;
2. time-block split within recording with a boundary purge;
3. participant-disjoint split.

## Primary metrics
Accuracy, balanced accuracy, AUROC, macro-F1, Brier score, and expected calibration error.

## Uncertainty
Every headline result uses participant-clustered 95% bootstrap intervals (5,000 draws). Standard deviation across optimisation seeds is reported separately and is not treated as sampling uncertainty.

## Confound permutation
At least 1,000 label permutations, with labels permuted within sex strata.

## QC
The accuracy equivalence margin is fixed at ±3 percentage points before testing.
The primary QC analysis is a train-by-test factorial: all/all, all/strict, strict/all, strict/strict.

## Quality weighting
Alpha ∈ {{0, 1, 2, 4}}. The primary alpha selection criterion is validation Brier score. Ties do not automatically favour alpha=0.

## ASEEG public-data constraint
The public ASEEG release is the authors' 128-Hz minimally preprocessed release. The acquisition was at 500 Hz, but the native 500-Hz recordings are not part of Zenodo record 18029536. Therefore, 250/500-Hz ASEEG ablations require access to the original native recordings; upsampling the public 128-Hz files is prohibited.
"""
(OUT/"REVISION_ANALYSIS_PLAN.md").write_text(md, encoding="utf-8")
print("WROTE:", OUT)
print("PLAN SHA256:", sha)
