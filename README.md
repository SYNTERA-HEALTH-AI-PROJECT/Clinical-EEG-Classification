# How Evaluation Protocols Change Conclusions in Clinical EEG Classification

Research-code archive for the clinical-EEG evaluation-protocol study. This repository groups the **Original Experiments**, and the **Revision (R00–R13)** into traceable, separate phases.

> **Status — publication preparation.** Source programs and notebooks were recovered from project archives, but full end-to-end reruns, third-party licensing, data-distribution permissions, and environment lockfile verification are **not claimed**. Some scripts require the original authors' EEG data, a locally checked-out MTDNet implementation, checkpoints, or intermediate results that are deliberately not redistributed here. 

## Study overview

The project studies how participant-independent evaluation, window leakage, quality-control choices, metadata and spectral baselines, cohort shift, and explanation methods affect interpretation of clinical EEG classification. This repository is a **research record**, not a clinical diagnostic tool.

## Directory guide

| Path | Contents |
|---|---|
| `Original Experiments/` | Original ASEEG/ADFTD scripts and corresponding Colab notebooks, retaining source phase names |
| `Revision/` | R00–R13 revisions, each stage and later completion code kept separately |


## Set up

1. Use a Python environment compatible with your operating system and PyTorch installation. See `requirements.txt` .
2. Obtain the datasets separately from their authorized providers.
