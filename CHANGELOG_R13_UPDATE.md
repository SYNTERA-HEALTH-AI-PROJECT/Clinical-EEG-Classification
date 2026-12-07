# R13 — Update Log

This changelog documents the final analysis and reproducibility updates for the R13 reduced FAIR experiment.

## 5 December 2026 — Final 60-job analysis

### Experimental design

- Completed 60 training jobs: 3 repeats × 5 participant-disjoint outer folds × 2 seeds × 2 models (MTDNet and EEGNet).
- Used diagnosis-stratified outer folds, distinct from the original manuscript's diagnosis-and-sex-stratified splits.
- Evaluated 30 sampled hyperparameter configurations using four participant-disjoint inner folds.
- Applied a maximum of 40 epochs per inner-fold fit, with a batch size of 64.
- Selected hyperparameters by mean inner-fold balanced accuracy and determined the final refit duration from the median best-validation epoch.

### Final statistical analysis

- Recomputed the final results from 1,212 held-out prediction records.
- Calculated balanced accuracy and AUROC separately for each of the six repeat-by-seed runs, then averaged the run-level metrics.
- Computed paired, diagnosis-stratified participant-bootstrap confidence intervals with 5,000 resamples (seed 20261205).
- Retained participant-level probability averaging as a secondary sensitivity analysis.

**Primary results:**

| Metric | MTDNet | EEGNet | Difference (MTDNet − EEGNet) | 95% CI |
|---|---:|---:|---:|---|
| Balanced accuracy | 0.6275 | 0.6463 | −0.0188 | [−0.0598, 0.0209] |
| AUROC | 0.6668 | 0.7059 | −0.0392 | [−0.0834, 0.0037] |

Both primary confidence intervals include zero. The probability-averaged sensitivity analysis produces a different balanced-accuracy ordering and should not be treated as interchangeable with the primary analysis.

### Reproducibility checks

- Verified that the supplied Colab and Kaggle training scripts were byte-identical.
- Confirmed matching file hashes for all 101 input NPZ files across the two environments.
- Confirmed the same recorded MTDNet commit: `d545846321331d74684a3f86e20d9e0a7bb4b20d`.
- Reviewed configuration differences across archived jobs. Recovered differences for nine jobs were limited to file paths, with no change to recorded training hyperparameters. Historical configurations for another 23 flagged jobs were not independently available for verification.

### Code and reporting updates

- Identified `recompute_r13.py` as the **final analysis script** for the reported 60-job results.
- Retained `R13_FAIR_REDUCED_ASEEG_EC_COLAB.ipynb` for execution of the training experiment. Its earlier analysis step is superseded by `recompute_r13.py`.
- Documented the distinction between the run-averaged primary analysis and the participant-probability-averaged sensitivity analysis.
- Documented the experiment's split strategy, hyperparameter search, model-selection procedure and external MTDNet dependency.

## Reproducibility limitations

The R13 code depends on access to the relevant EEG inputs, participant manifests and the specified MTDNet implementation. The complete training and analysis results cannot be regenerated from the code alone without those inputs.

The checks above establish consistency of the available training files and recorded configurations; they do not prove that the entire Colab and Kaggle runtime environments were identical.
