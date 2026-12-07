# R13 — Reduced FAIR Comparison (ASEEG, Eyes Closed)

This folder contains the code and supporting materials for the reduced 60-job FAIR experiment comparing MTDNet and EEGNet on the ASEEG eyes-closed dataset.

## Experimental design

The experiment consists of:

- 3 repeats
- 5 participant-disjoint outer folds per repeat
- 2 random seeds
- 2 models: MTDNet and EEGNet

This gives **60 completed training jobs**.

The outer folds were stratified by diagnosis. They are separate from the diagnosis-and-sex-stratified folds used in the original manuscript analyses.

Within each job, hyperparameter tuning used 30 sampled configurations and four participant-disjoint inner folds. Training was limited to 40 epochs per inner-fold fit, with a batch size of 64.

## Files

| File | Purpose |
|---|---|
| `R13_FAIR_REDUCED_ASEEG_EC_COLAB.ipynb` | Colab notebook for executing the reduced 60-job experiment |
| `EEG_ALL_REVIEW_EXPERIMENT_CODES_20261129.zip` | Archived experiment code package used by the execution workflow |
| `config.example.json` | Example configuration for the experiment |
| `manifest_schema.csv` | Expected structure of the participant manifest |
| `recompute_r13.py` | Final analysis script for the completed 60-job experiment |
| `results/` | Supporting summary results, where available |

The experiment requires access to the relevant EEG data and its external software dependencies, including the MTDNet implementation used for training.

## Final analysis — important

**`recompute_r13.py` is the authoritative analysis script for the final reported R13 results.**

The analysis step originally included in `R13_FAIR_REDUCED_ASEEG_EC_COLAB.ipynb` is an earlier version and has been superseded by `recompute_r13.py`.

The notebook should be used for the experiment execution workflow. The final reporting of results should use the corrected analysis script.

### Primary aggregation

The final analysis computes balanced accuracy and AUROC separately for each of the six repeat-by-seed runs and averages the six run-level metrics.

Paired, diagnosis-stratified participant-bootstrap confidence intervals are calculated with 5,000 resamples (seed 20261205).

### Sensitivity analysis

Participant-level probability averaging across the six runs is reported separately as a sensitivity analysis.

This method is not interchangeable with the primary run-averaged approach.

## Final primary results

| Metric | MTDNet | EEGNet | Difference (MTDNet − EEGNet) | 95% CI |
|---|---:|---:|---:|---|
| Balanced accuracy | 0.6275 | 0.6463 | −0.0188 | [−0.0598, 0.0209] |
| AUROC | 0.6668 | 0.7059 | −0.0392 | [−0.0834, 0.0037] |

Both confidence intervals include zero, so the primary analysis does not establish a clear performance difference between the two models.

## Reproducibility notes

The original experiment was run using Google Colab and Kaggle. The supplied training drivers and input NPZ files were checked for consistency across environments.

Reproducing the training requires the original EEG inputs, participant manifest, the experiment configuration and the specified MTDNet implementation.

Reproducing the final statistical analysis requires the held-out prediction files from the completed 60 jobs.

The participant-probability-averaged estimates from the earlier notebook analysis should not be reported as the primary R13 results.

For the analysis changes and reproducibility checks, see the repository-level `CHANGELOG_R13_UPDATE.md`.
