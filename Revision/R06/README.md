# R06 — QC train-by-test factorial, equivalence, alpha curve and threshold sensitivity

This phase implements the QC-specific requested action in `REview.docx`.

## Scientific questions

1. Separate train-time from test-time QC effects with a 2x2 factorial:
   - Train ALL / Test ALL
   - Train ALL / Test STRICT
   - Train STRICT / Test ALL
   - Train STRICT / Test STRICT
2. Keep the evaluated participant set identical across the four cells.
   - EC: 101 participants
   - EO: 96 strict-eligible participants; `sz17` is excluded from **all four** EO cells.
3. Re-score the legacy EO all-window model on the same 96 retained participants.
4. Re-run quality weighting with alpha in `{0,1,2,4}`.
   - Alpha is selected using **validation Brier score**.
   - Test data are never used to choose alpha.
5. Use a prespecified equivalence margin of **±3 accuracy points**.
   - Paired participant-level TOST.
   - Participant bootstrap 95% interval is reported alongside TOST.
6. Run a difference-in-differences analysis for EC vs EO.
7. Sweep nine prespecified threshold pairs:
   - peak-to-peak in `{250,300,350}` uV
   - max jump in `{125,150,175}` uV
   - the original `300/150` reconstruction must match the archived QC mask exactly.
8. Provide a source-rebuild branch for 500-Hz ASEEG files if those source files are available.
9. Check whether non-derivative raw ADFTD BIDS EEG is actually available before claiming a raw-ADFTD QC replication.

## Runtime

The heavy part is the factorial training:

- 2 conditions
- 2 train policies
- 10 repeats
- 5 folds
- 3 seeds

Total = **600 neural-network fits**.

Do **not** run these sequentially on one Colab. This is expected to exceed 24 hours by a large margin.
The package is intentionally split into one independent job per condition/repeat/fold/seed/train-policy.

The quality-alpha and threshold stages do not train MTDNet and are much lighter.

## First-time setup

```python
PKG="/content/drive/MyDrive/ASEEG2/Revision/R06_QC_FACTORIAL"
CFG=f"{PKG}/R06_CONFIG.json"

!python "{PKG}/00_setup_official_repo.py" --config "{CFG}"
!python "{PKG}/00_preflight.py" --config "{CFG}"
```

If your Drive uses `/MyDrive/ASEEG/...` rather than `/MyDrive/ASEEG2/...`, the config contains both revision-root candidates.
For dataset paths, edit `R06_CONFIG.json` only if none of the listed candidates matches your Drive.

## Build threshold masks once per condition

```python
!python "{PKG}/03_build_threshold_masks.py" --config "{CFG}" --condition ASEEG_EC
!python "{PKG}/03_build_threshold_masks.py" --config "{CFG}" --condition ASEEG_EO
```

The `300/150` reconstructed masks are required to match the original mapped QC manifests exactly.

## Parallel factorial training

### Direct command

```python
!python "{PKG}/01_factorial_single.py" \
  --config "{CFG}" \
  --condition ASEEG_EC \
  --repeat 1 \
  --fold 1 \
  --seed 2026 \
  --train-policy ALL
```

Change the five selectors on another account.

### Easier job-ID mode

`R06_FACTORIAL_ASSIGNMENTS.csv` contains all 600 independent training jobs.

```python
JOB_ID=1
!python "{PKG}/10_run_assignment.py" \
  --pkg "{PKG}" --config "{CFG}" \
  --stage factorial --job-id "{JOB_ID}"
```

Run a different `JOB_ID` on each account.

## Live progress

Every factorial run writes:

- `PROGRESS.json`
- `progress.log`
- `training_history.csv`
- `resume_state.pt`
- `best.pt`

The console prints epoch and batch progress.

Example monitor:

```python
RUN_DIR="/content/drive/MyDrive/ASEEG2/Revision/CLINICAL_EEG_REVISION_RESULTS/R06_QC_FACTORIAL/01_FACTORIAL/ASEEG_EC/rep01_fold1_seed2026_trainALL"

!python "{PKG}/11_monitor_run.py" --run-dir "{RUN_DIR}" --watch --interval 30
```

If Colab disconnects, rerun the exact same factorial command. Training resumes from the last completed epoch.

## Quality alpha stage

Run only after the corresponding **STRICT-trained factorial run** is complete.

```python
!python "{PKG}/02_quality_alpha_single.py" \
  --config "{CFG}" --condition ASEEG_EC \
  --repeat 1 --fold 1 --seed 2026
```

Or use `R06_QUALITY_ALPHA_ASSIGNMENTS.csv` with `10_run_assignment.py --stage quality`.

## Threshold evaluation

Run only after:

1. the condition's threshold masks are built, and
2. the corresponding **ALL-trained factorial run** is complete.

```python
!python "{PKG}/04_threshold_eval_single.py" \
  --config "{CFG}" --condition ASEEG_EC \
  --repeat 1 --fold 1 --seed 2026
```

Or use `R06_THRESHOLD_EVAL_ASSIGNMENTS.csv` with `--stage threshold`.

## Legacy EO 96-participant re-score

No training:

```python
!python "{PKG}/05_legacy_eo_common96.py" --config "{CFG}"
```

## Status

```python
!python "{PKG}/07_status.py" --config "{CFG}"
```

Expected before finalisation:

- Factorial EC ALL = 150/150
- Factorial EC STRICT = 150/150
- Factorial EO ALL = 150/150
- Factorial EO STRICT = 150/150
- Quality alpha EC = 150/150
- Quality alpha EO = 150/150
- Threshold eval EC = 150/150
- Threshold eval EO = 150/150

## Final analysis

```python
!python "{PKG}/06_finalize.py" --config "{CFG}"
```

It produces:

- factorial repeated-CV metrics and summary
- paired participant effects
- ±3-point TOST equivalence table
- participant-bootstrap intervals
- EC-vs-EO difference-in-differences
- quality alpha curves and selected-alpha distribution
- quality-weighting equivalence test
- threshold sensitivity summaries
- PNG and PDF paper figures

## 500-Hz source rebuild (conditional)

Only run if the original 500-Hz ASEEG source files are actually available:

```python
!python "{PKG}/08_optional_aseeg_500hz_rebuild.py" \
  --config "{CFG}" --condition ASEEG_EC
```

This branch creates:
- a scripted 500 -> 128 Hz rebuild,
- all-window NPZs,
- a 5-s QC audit,
- the 1-s mapped strict-QC manifest.

Treat it as a **separate replication source**. Do not replace the archived 128-Hz experiment silently.

## Raw ADFTD check (conditional)

```python
!python "{PKG}/09_optional_adftd_raw_preflight.py" --config "{CFG}"
```

If non-derivative raw BIDS EEG is absent, the script records `SKIPPED`.
Derivative files must not be presented as raw-QC evidence.
If raw EEG is found, use the inventory before launching a separate raw-ADFTD QC replication.
