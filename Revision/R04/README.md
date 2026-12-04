# R04 resume-safe four-account package

Use four Colab accounts in parallel, one notebook per task:
- `R04_ASEEG_EC_RESUME.ipynb`
- `R04_ASEEG_EO_RESUME.ipynb`
- `R04_ADFTD_BINARY_RESUME.ipynb`
- `R04_ADFTD_THREECLASS_RESUME.ipynb`

The package is designed to survive Colab disconnections.

## Checkpoints
- Stage 02 saves one CSV per participant immediately.
- Stage 03 saves one metrics JSON + prediction CSV per repeat/fold/model job.
- Stage 05 saves one metrics JSON + predictions + checkpoint per repeat/fold/seed model.
- Re-running the same cell skips completed work.

## Resource strategy
- Stages 01-04 and 06 use CPU; do not spend GPU quota on them.
- Stage 05 is the only GPU-benefiting stage.
- Stage 05 processes 5 models per invocation by default; reconnect/re-run as needed.
- If CUDA OOM occurs, the current run retries with a smaller batch size.
- ADFTD feature extraction uses 32-crop streaming batches and never loads the full cohort into RAM.

## ADFTD inputs
The package uses the canonical pre-revision archives:
- `Phase13_AD_binary_ready.zip`
- `Phase15_ADFTD_FTD_addon.zip`

It validates 65 subjects / 53,215 binary crops and 88 subjects / 69,794 three-class crops before use.

## Retention controls
The package includes participant-level retention inputs extracted from the validated pre-review EC Phase7 and EO V5 outputs so the reviewer-requested retention baseline is not silently omitted.
