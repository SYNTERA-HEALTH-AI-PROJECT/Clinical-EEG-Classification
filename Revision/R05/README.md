# R05 — ADFTD robustness requested in Reviewer M5

R03 already completed the requested standard repeated participant-disjoint CV:
- 10 repeats × 5 folds × 3 seeds for ADFTD binary
- 10 repeats × 5 folds × 3 seeds for ADFTD three-class

R05 reuses those 300 standard fits instead of retraining them.

## New fits required
- LOSO binary: 65 × 3 seeds = 195
- LOSO three-class: 88 × 3 seeds = 264
- Three-class class-balanced loss: 10 × 5 × 3 = 150
- Two-stage Stage A (HC vs dementia): 150
- Two-stage Stage B (FTD vs AD): 150
- Total new neural fits = 759

Sequential execution on one CPU or one GPU is expected to take far more than 24 hours.
Use the assignment CSVs to distribute single jobs across accounts.

## Setup
```python
!python 00_setup_official_repo.py --config R05_CONFIG.json
!python 00_prepare_adftd_from_archives.py --config R05_CONFIG.json
```

## Reuse standard repeated CV
```python
!python 01_reuse_r03_repeated_cv.py --config R05_CONFIG.json
```

## One LOSO job
```python
!python 02_loso_single.py --config R05_CONFIG.json \
 --task ADFTD_BINARY --test-subject sub-001 --seed 2026
```

## One class-balanced job
```python
!python 03_class_balanced_single.py --config R05_CONFIG.json \
 --repeat 1 --fold 1 --seed 2026
```

## One two-stage A job
```python
!python 04a_two_stage_A_single.py --config R05_CONFIG.json \
 --repeat 1 --fold 1 --seed 2026
```

## One two-stage B job
```python
!python 04b_two_stage_B_single.py --config R05_CONFIG.json \
 --repeat 1 --fold 1 --seed 2026
```

After A and B for the same repeat/fold/seed:
```python
!python 04c_two_stage_combine.py --config R05_CONFIG.json \
 --repeat 1 --fold 1 --seed 2026
```

Every neural job is resume-safe at the epoch level and writes:
- `resume_state.pt`
- `training_history.csv`
- `PROGRESS.json`
- `progress.log`
- `test_subject_predictions.csv`
- `run_metrics.json`

## Final
```python
!python 06_status.py --config R05_CONFIG.json
!python 05_finalize.py --config R05_CONFIG.json
```


## Reuse completed R04 ADFTD cache (recommended)

R05 should not rebuild ADFTD if the validated R04 cache already exists.

Preferred cache:
`/content/drive/MyDrive/ASEEG/Revision/CLINICAL_EEG_REVISION_RESULTS/R04_ADFTD_PREPARED_CACHE`

Run first:

```python
!python "{PKG}/00_check_reused_r04_cache.py" --config "{CFG}"
```

Expected:
- binary: 65 participants / 53,215 crops
- three-class: 88 participants / 69,794 crops
- all annotation-referenced `.npy` files present

If this passes, skip `00_prepare_adftd_from_archives.py`.
All R05 training scripts automatically use the R04 cache.

The archive-preparation script is retained only as a fallback for accounts
where the R04 cache is unavailable.


## Live progress logging
Every neural R05 job prints progress directly to Colab and also writes `progress.log`, `PROGRESS.json`, and `training_history.csv` in its run directory. The default is a log update every 10 training/prediction batches plus every epoch. To inspect a running job from another cell:

```python
!python "{PKG}/07_monitor_single_run.py" --run-dir "{RUN_DIR}"
```

For continuous refresh:

```python
!python "{PKG}/07_monitor_single_run.py" --run-dir "{RUN_DIR}" --watch --interval 30
```

`log_every_batches` in `R05_CONFIG.json` changes logging frequency only; it does not change model training.
