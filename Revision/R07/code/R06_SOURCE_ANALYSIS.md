# R06 QC Factorial — Verified Analysis (18 November 2026)

**Source:** `R06_QC_FACTORIAL-20261118T214343Z-1-001.zip` (user-supplied). This report summarizes actual archived tables and inventories; it does not infer results that are not saved.

## 1. Completion and input audit

- `06_FINAL/R06_STATUS.json`: `COMPLETE`, 240 factorial repeat–seed rows, 300 quality-alpha repeat–seed rows, 1080 threshold repeat–seed rows.
- Verified 600 distinct factorial runs with `DONE.json`, `best.pt`, `train_norm.npz`, `metrics.json`, test-ALL/test-STRICT predictions: 150 train-ALL and 150 train-STRICT models for **each** of EC and EO. All 600 DONE files have `status=COMPLETE`.
- `00_PREFLIGHT/PREFLIGHT.json`: `PASS`. EC 101 participants, 60,417 all windows, 54,754 strict windows. EO 97 available participants, but 96 in the paired factorial (excluded `sz17`, whose strict eligibility was zero), 58,087 all windows and 44,704 strict windows as reported in the preflight.
- The outputs include 9 peak-to-peak × jump QC threshold pairs per condition: P2P = 250, 300, 350 µV; jump = 125, 150, 175 µV. Original threshold reference 300/150 µV.
- Output includes six paper figures as PDF plus PNG counterparts.

## 2. Train × test QC factorial results

**Balanced accuracy, mean across 10 repeats × 3 seeds**:

| Policy (train/test) | ASEEG EC | ASEEG EO |
|---|---:|---:|
| ALL / ALL | 0.636261 | 0.625319 |
| ALL / STRICT | 0.637784 | 0.607087 |
| STRICT / ALL | 0.639039 | 0.609667 |
| STRICT / STRICT | 0.636582 | 0.595536 |

**Accuracy** across the same repetitions:

| Policy (train/test) | ASEEG EC | ASEEG EO |
|---|---:|---:|
| ALL / ALL | 0.635974 | 0.625347 |
| ALL / STRICT | 0.637294 | 0.608681 |
| STRICT / ALL | 0.638944 | 0.609375 |
| STRICT / STRICT | 0.636304 | 0.596528 |

The **EC** ALL/ALL → STRICT/STRICT accuracy change is **+0.000330** (+0.033 percentage points); the **EO** difference is **−0.028819** (−2.882 percentage points) on the 96 shared participants.

### Participant-level paired equivalence (±3 percentage points)

- EC combined STRICT/STRICT minus ALL/ALL: difference `+0.000330`, participant-bootstrap 95% interval `[−0.017492, +0.018812]`, paired TOST `p=0.000805`: **equivalent** within ±0.03 for this preselected margin.
- EO combined: difference `−0.028819`, participant-bootstrap 95% interval `[−0.051398, −0.005208]`, paired TOST `p=0.459985`: **not equivalent** within ±0.03. Although the point estimate is just within the margin, uncertainty is too large to establish equivalence.
- EO test-policy effect with ALL training: difference `−0.016667`, TOST `p=0.041279` (equivalent at the ±3-point margin, but borderline). Its 95% interval crosses the −3-point margin; equivalence is judged from the 90% TOST interval, not from the 95% interval.

**Interaction / Difference-in-Differences:** `(STRICT/STRICT−ALL/ALL)_EC − (STRICT/STRICT−ALL/ALL)_EO = +0.028472`, participant-bootstrap 95% interval `[+0.001727, +0.054861]`, unadjusted two-sided bootstrap `p=0.0388`. This is evidence of state-dependent QC effects in this cohort, not a universal clinical preprocessing recommendation.

## 3. Quality-alpha analysis

**Validation selection by Brier score**, not validation accuracy:

| Condition | α=0 accuracy | Selected-α accuracy | Δ (selected − α0) | Equivalence ±3pp |
|---|---:|---:|---:|---|
| EC | 0.636304 | 0.634653 | −0.001650 | yes (p≈2.74e−33) |
| EO | 0.596528 | 0.593750 | −0.002778 | yes (p≈1.74e−13) |

Brier (lower is preferable): EC α0 0.2390155, selected 0.2390563; EO α0 0.2486630, selected 0.2492016. Selected α did not outperform α0 on these held-out metrics.

**α selected per 150 folds/seed runs**:

| α | EC | EO |
|---:|---:|---:|
| 0 | 90 | 97 |
| 1 | 4 | 8 |
| 2 | 5 | 9 |
| 4 | 51 | 36 |

Unlike the original exploratory folds, nonzero α is selected in a substantial minority of runs; the null result is thus not solely due to a tie-breaking rule forcing α=0.

## 4. Threshold sweep and common cohort

R06 evaluates 9 threshold pairs per recording state and 2 analyses: available-case and common-across-thresholds. EO's strict threshold cohort can decrease to 95 at the most restrictive P2P = 250 µV setting, whereas the 300/150 baseline uses 96. Paired/common-case threshold comparisons are preferable to naïvely comparing different participant counts. EC changes over the 9 threshold combinations are small; EO performance varies with the chosen thresholds and the number of eligible participants.

The separately archived **legacy EO V5 model** was also re-scored after excluding sz17: 97→96 participants; accuracy 0.680412→0.677083, balanced accuracy 0.682340→0.679565. **These legacy fixed-fold results should not be mixed directly with the new repeated-CV factorial metrics** because they come from a different evaluation design.

## 5. Limits and unresolved reviewer requirements

The ZIP does not contain a completed, documented reconstruction of ASEEG from **native 500 Hz source recordings**; the R06 preflight also lists `phase1_5s_qc` for EC as `None`. The saved threshold-mask analysis is real, but it is not equivalent to verification of the full 500→128 Hz preprocessing provenance. No saved R06 experiment documents repeating the QC finding on **raw ADFTD BIDS EEG**. Therefore, Reviewer M7 is **substantially addressed by the factorial/equivalence, α, threshold and EO-common-cohort analyses, but the native 500 Hz and raw ADFTD branches remain unverified**.

Multiple exploratory QC/threshold contrasts should not be described as independently confirmatory without a prespecified analysis family and multiplicity control. The smallest effects remain cohort-dependent, even when statistically detectable.

## 6. Next: R07 / Reviewer M8

R07 targets within-method explanation stability, cross-method agreement with chance and perturbation-magnitude calibration, expected-gradients SHAP 32/128/512 convergence, channel rank intervals, deletion/insertion, frequency occlusion, actual top-k channel-removal retraining and parameter/label/synthetic sanity checks. Existing R06 train-ALL checkpoints and train-only normalization can be reused without retraining for the main XAI and SHAP analyses; channel removal and label randomization still require separate model training.
