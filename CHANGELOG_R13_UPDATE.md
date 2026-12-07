# R13 — update log

This note records the changes I made after checking the 60-job R13 outputs and the follow-up analyses. The manuscript edits are provided separately for co-author review; I have not merged them into Overleaf.

## 5 December 2026 — R13 reanalysis

- I reanalysed the 1,212 held-out predictions from the 60 completed jobs using the same primary aggregation convention as the paper: metrics within each of the six repeat-by-seed runs, followed by averaging across runs.
- I recomputed paired participant-bootstrap confidence intervals with 5,000 resamples (seed 20261205). The run-averaged BAcc values were 0.6275 (MTDNet) and 0.6463 (EEGNet); the MTDNet-minus-EEGNet difference was -0.0188, with a 95% CI of [-0.0598, 0.0209]. For AUROC the corresponding values were 0.6668 and 0.7059, with a difference of -0.0392 and 95% CI [-0.0834, 0.0037].
- I kept the original participant-probability-averaged estimates as a separate sensitivity analysis. The aggregation rules produce different BAcc orderings, so they must not be presented as interchangeable estimates.
- I documented the 30-candidate, four-inner-fold tuning procedure, the search spaces, 40-epoch cap, batch size of 64, final refit-epoch rule, and the R13 diagnosis-stratified outer splits.
- I compared the Colab and Kaggle training scripts and input data. The supplied trainer files were byte-identical; all 101 input NPZ hashes matched. Both environments reported MTDNet commit d545846321331d74684a3f86e20d9e0a7bb4b20d.
- For nine jobs (1, 2, 3, 45, 46, 52, 57, 58 and 60), the recovered Kaggle configuration matched the recorded hash; its differences from the locked configuration were limited to `manifest`, `official_repo` and `output_root` paths. The historical configuration for the other 23 flagged jobs was not independently recovered here; the co-author's earlier assessment was that the participant-list path was the only difference.

## Follow-up checks from the same revision

- I aligned the QC-equivalence sensitivity wording with the R06 analysis of 96 shared participants, the accuracy endpoint, and the original 12,000-resample intervals.
- I compared R03 and R12 predictions and found different test-fold assignments and training recipes; the gap between their reported ADFTD results cannot be interpreted as the isolated effect of electrode shuffling.
- I located the original R07 synthetic-control result (`synthetic_recovery_summary.json`): 150 simulated participants, test BAcc 0.8333 and AUROC 0.8796. This corrects the earlier note saying that the source could not be found. The result is a synthetic control, not evidence of anatomical localisation in clinical EEG.
- I completed exploratory R07 SHAP comparisons against channel variance and alpha-power rankings, and a classical spectral-baseline transfer between Warsaw and Moscow. Both require care in interpretation because channel-index correspondence or cross-cohort preprocessing assumptions remain to be independently verified.
- I completed an exploratory R06 sex+age+QC baseline from the official first-version ASEEG participant workbook and archived QC results. The demographic discrepancies in the workbook still need clarification from the dataset authors.
- I compared the published file inventories of ASEEG Zenodo records 18029536 and 24279297; this does not establish whether the EEG signals inside the differently packaged archives changed. The study used only the checksum-verified first version downloaded on 4 October 2026.

## Manuscript-review package status

The proposed `.tex` amendments and supporting tables are organised here for coauthor review. None of these amendments has been merged into the main Overleaf project. Code publication is being managed separately. The same changelog is also available in `03_COAUTHOR_COMMUNICATION/`.
