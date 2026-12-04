# R09 Results: scientific and provenance audit

This report is generated directly from the supplied ZIP. It does not create or alter training results.

- Final JSON status: **COMPLETE**, reported jobs: **907**.
- Archived original assignment CSV: **600** jobs; run_metrics.json files: **907**; unique run IDs: **907**.
- Job IDs present in result folders but absent from archived assignment CSV: **307** (range 601–907).
- Assignment IDs without run_metrics.json: **0**.

## Within-cohort and cross-cohort results
- P1_WITHIN: ADFTD_BINARY → ADFTD_BINARY, 19 channels, N=65, jobs=150, BAcc=0.799, AUROC=0.844.
- P1_WITHIN: ASEEG_EC → ASEEG_EC, 19 channels, N=101, jobs=150, BAcc=0.664, AUROC=0.718.
- P1_WITHIN: ASEEG_EO → ASEEG_EO, 19 channels, N=97, jobs=150, BAcc=0.690, AUROC=0.702.
- P1_WITHIN: MOSCOW_SZ → MOSCOW_SZ, 16 channels, N=84, jobs=150, BAcc=0.845, AUROC=0.919.
- P1_WITHIN: WARSAW_SZ → WARSAW_SZ, 16 channels, N=28, jobs=150, BAcc=0.786, AUROC=0.842.
- P1_WITHIN: WARSAW_SZ → WARSAW_SZ, 19 channels, N=28, jobs=150, BAcc=0.750, AUROC=0.821.
- P2_PAIRWISE: MOSCOW_SZ → WARSAW_SZ, 16 channels, N=28, jobs=3, BAcc=0.500, AUROC=0.398.
- P2_PAIRWISE: WARSAW_SZ → MOSCOW_SZ, 16 channels, N=84, jobs=3, BAcc=0.500, AUROC=0.230.

## Transfer gap on same target participants and channel set
- MOSCOW_SZ → WARSAW_SZ: BAcc 0.786 within target vs 0.500 transfer; gap=0.286 (reported CI 0.120–0.428).
- WARSAW_SZ → MOSCOW_SZ: BAcc 0.845 within target vs 0.500 transfer; gap=0.345 (reported CI 0.262–0.418).
- Site probe on n=112 participants: accuracy=0.973; BAcc=0.958. Dataset identity is strongly predictable and potentially confounding.

## Interpretation and limits
- Good within-cohort results do **not** establish transportability: transfer BAcc at chance in both Warsaw↔Moscow directions.
- Two different Warsaw within-cohort runs exist: a 19-channel and a harmonized 16-channel version. Use the **16-channel** baseline for transfer-gap comparisons; do not double-count Warsaw as two independent cohorts.
- Cross-cohort results are limited to 3 seeds per direction, not 150 repeated external evaluations. Baseline P1 uses 10×5×3 resampling; methods and training-data sizes differ.
- ASEEG channel identities remain unnamed and cannot currently support validated ASEEG→Warsaw/Moscow transfer. No external dementia cohort is evaluated here.
- The aggregated metrics are calculated after averaging 30 out-of-fold probabilities per participant (P1) and 3 predictions per participant (P2). They are not 30 independent observations per patient.
- P3 pooled-model leave-one-cohort-out jobs are absent. P3 site probe exists but is not pooled classification.
- Archived `01_JOBS/R09_ASSIGNMENTS.csv` and `01_JOBS/JOBS_STATUS.json` are stale relative to run folders; preserve run evidence and archive a newly reconciled inventory before submission.
- The ZIP contains a preflight audit from before Moscow was added; provenance should be regenerated against the final code/registry and channel-order evidence checked.
- Site probe is a cohort-identity classifier, not a clinical-diagnosis classifier; age, instrumentation, population and acquisition differences are all possible causes.
- This dataset contains no evidence to attribute transfer failure to a single mechanism or to conclude a universal failure of the method.

## Complete checklist before final manuscript
- Regenerate and freeze full job assignment and preflight manifest without changing completed checkpoints; document code/manifest hashes. Confirm no duplicated participants across independent cohorts.
- Report P3 pooled leave-one-cohort-out and dementia external transfer as unavailable/not tested unless the actual experiments and independent datasets are provided. Do not mark all of reviewer M6 complete.
- Verify physical electrode order and source units from Moscow documentation before reporting a spatially harmonized transfer conclusion; runtime `channel_verified=True` alone is insufficient evidence.
