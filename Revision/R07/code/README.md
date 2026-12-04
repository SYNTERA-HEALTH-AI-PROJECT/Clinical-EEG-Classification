# R07 — ASEEG explanation reliability and faithfulness (Reviewer M8)

## Scope and scientific safeguards

This is **not new model development**. R07 reuses the 300 **train-ALL** checkpoints (150 EC + 150 EO) from the 600 trained checkpoints in R06. All model weights and train-only channel mean/std are read from the corresponding `R06_QC_FACTORIAL/01_FACTORIAL/<condition>/repXX_foldY_seedZZZZ_trainALL/` directory. These models have 19 input channels, first-layer width 64 and a two-class head. The official model source SHA256 is checked against the checkpoint metadata and execution stops if it differs.

R07 focuses on the Reviewer M8 requests:
- Within-method ceilings across window subsets, model seeds, and repeated outer participant splits.
- Mean replacement, circular shift, cross-participant channel swap, integrated gradients, and frequency-band occlusion.
- Quantified input-perturbation magnitude and a matched-input-dose control for the three perturbation methods.
- Spearman correlations, Kendall's W with a permutation null, and top-3 intersection vs chance **9/19 = 0.473684 channels**.
- Train-only-background expected-gradients SHAP, sample convergence at **32/128/512**, 3 explanation windows per participant, participant-clustered channel-score confidence intervals.
- Channel deletion/insertion trajectories, a seeded random-ranking control, and *actual training* after validation-selected top-3/top-5 channel removal vs random-3 removal.
- Model-parameter randomisation, training-participant-label randomisation (training again), and a separate synthetic known 10 Hz oscillation injected into channel Ch07.

**Important:** ASEEG electrode order is not independently mapped: outputs use `Ch01` ... `Ch19`, not anatomical names. The ADFTD electrode-shuffling confound and no-shuffling SHAP re-training are separate from this ASEEG-centered R07 package; do not mark these as completed by R07. SHAP expected-gradients values are algorithm-dependent estimates, not clinical biomarkers.

## Files and run order

Put the **whole** extracted folder into Drive, e.g.:
`/content/drive/MyDrive/ASEEG2/Revision/R07_XAI_RELIABILITY`

Edit only **R07_CONFIG.json** as needed, particularly `r06_root` (the *extracted R06 result folder*) and `out_root`. The two existing raw-window paths in the config were recovered from the R06 `PREFLIGHT.json` submitted by the user:
- EC: `/content/drive/MyDrive/ASEEG_MTDNET_PHASE2/all_windows`
- EO: `/content/drive/MyDrive/ASEEG_EO_FULL_V5/WORK/01_all_windows`

These folders must contain `subject_manifest.csv` and `subjects/<subject_id>.npz` with `X [n_windows,19,128]`.

**In Google Colab** after mounting Drive:

```python
PKG = '/content/drive/MyDrive/ASEEG2/Revision/R07_XAI_RELIABILITY'
CFG = f'{PKG}/R07_CONFIG.json'

!python -u '{PKG}/code/01_preflight.py' --config '{CFG}' --setup-repo
```

`--setup-repo` clones/checks out the official MTDNet commit **d545846321331d74684a3f86e20d9e0a7bb4b20d** if needed. If your repository is already at that exact commit, `--setup-repo` is optional; source hash validation always remains active. R06 source and checkpoints must not be modified.

### Step A — Main XAI analyses (no training)

```python
JOB_ID=1
!python -u '{PKG}/code/02_main_attributions.py' --config '{CFG}' --job-id {JOB_ID}
```

`jobs/R07_main_ASSIGNMENTS.csv` contains **300 independent jobs** (`10 repeats × 5 folds × 3 seeds × EC/EO`). Assign different IDs to different Colab accounts. Each job uses a single R06 checkpoint, processes up to 3 test participants, and saves each participant's JSON separately. Window subsets are deterministic and identical across model seeds; no retraining is performed.

### Step B — SHAP convergence (expensive, independent)

```python
JOB_ID=1
!python -u '{PKG}/code/03_shap_convergence.py' --config '{CFG}' --job-id {JOB_ID}
```

`jobs/R07_shap_ASSIGNMENTS.csv` also contains 300 independent jobs. Each job explains one held-out participant using three windows and a background from **training participants only**. It computes SHAP expected gradients for 32/128/512 samples. Intermediate results for individual SHAP sample sizes are saved under `partials/` for restart safety. If you first need a smoke test, run job 1 only.

### Step C — Validation ranks for channel-removal retraining

```python
JOB_ID=1
!python -u '{PKG}/code/04_validation_rank.py' --config '{CFG}' --job-id {JOB_ID}
```

`jobs/R07_validation_ranking_ASSIGNMENTS.csv`: **30 jobs**, repetition 1, 5 folds, 3 seeds for both conditions. These derive a mean-replacement ranking from R06 **validation participants**, never from the test participants.

### Step D — Retraining after removing top-k channels

```python
JOB_ID=1
!python -u '{PKG}/code/05_retrain_job.py' --config '{CFG}' --job-id {JOB_ID}
```

`jobs/R07_retraining_ASSIGNMENTS.csv`: **90 jobs**. Conditions are `top3`, `random3` and `top5`. Each trains a new MTDNet from scratch with R06's matched split and train-only normalization, 30 epochs and 64 training windows/participant/epoch. Channel removal is applied to both training and evaluation. Epoch-level checkpoints, `progress.log`, and `PROGRESS.json` enable resume. Repeat 1 was designated for this ablation to limit cost; extending it requires changing/generating the assignment matrix **before** running.

### Step E — Sanity checks

```python
JOB_ID=1
!python -u '{PKG}/code/06_label_randomization_job.py' --config '{CFG}' --job-id {JOB_ID}

JOB_ID=1
!python -u '{PKG}/code/07_parameter_randomization.py' --config '{CFG}' --job-id {JOB_ID}

!python -u '{PKG}/code/08_synthetic_recovery.py' --config '{CFG}' --seed 41
```

10 label-randomization training jobs; 30 independent model-parameter randomization comparisons; 1 synthetic signal-recovery run. Synthetic data are generated separately; they are not patient EEG, and successful recovery must be **measured**, not assumed.

### Step F — Status and final figures

```python
!python -u '{PKG}/code/10_status.py' --config '{CFG}'
!python -u '{PKG}/code/09_finalize.py' --config '{CFG}' --allow-partial
```

Use `--allow-partial` only to inspect preliminary progress. For the **full final** R07 analysis, omit `--allow-partial`: the script refuses to mark R07 complete until all mandatory assignment groups and at least one synthetic run are present.

The outputs under `08_FINAL/` include CSV/JSON tables and `figures/*.png` plus `figures/*.pdf`:
- within-method reliability by windows, seeds and repeats;
- cross-method top-3 vs chance;
- Kendall's W and permutation null;
- deletion and insertion vs randomized ranks;
- channel-score 95% participant-bootstrap intervals;
- frequency-band occlusion heatmaps;
- SHAP expected-gradients 32/128/512 convergence and SHAP rank intervals;
- top-k removal/retraining comparisons;
- parameter, label and synthetic sanity summaries.

## Logging and resume

Every job prints its own progress directly to Colab (`python -u`). Logs and JSON checkpoints are placed within the run output folder. `PROGRESS.json` indicates the most recent participant/draw or epoch. To watch progress:

```python
!python -u '{PKG}/code/10_status.py' --config '{CFG}' --watch --interval 60
```

Main jobs resume from completed **participant** JSON files. SHAP resumes from completed **individual nsamples** partial files. Retraining resumes from the **last completed epoch**. Run the same job ID again after a disconnection; do not start two accounts with the same job ID concurrently on the same Drive.

## Data access

No data or weights are embedded in the R07 ZIP. The project reads your existing R06 checkpoints and ASEEG raw-window NPZs directly, read-only. No original 500-Hz ASEEG reconstruction is performed here: this is a separate unresolved provenance item in Review M7/M11. If `01_preflight` fails, correct input paths, inventory, repository commit or missing checkpoints before launching large jobs. Do not bypass the SHA256 integrity check.

## Limitations

This is a computational experiment package, not a claim that its R07 outcomes are already known. There are no generated XAI results until you run these scripts on your Drive. Test-set channel ranking is used for explanation assessment only; **retraining ranks come exclusively from validation participants**. All confidence intervals are participant-clustered. Independent cross-cohort transfer and training ADFTD without electrode shuffling are not covered by this package.
