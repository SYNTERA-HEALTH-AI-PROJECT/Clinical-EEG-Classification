# R09 static and synthetic execution report

- All Python scripts passed `python -m compileall` on the package.
- The end-to-end synthetic test (`tests/test_end_to_end_smoke.py`) ran to completion with two simulated independent 16-channel SZ cohorts, 20 participants each (10 HC/10 SZ), and a tiny **mock** network used only for software testing.
- Verified paths: preflight → deterministic assignment CSV → harmonic per-participant cache → P1 within-cohort training → P2 pairwise source-to-target transfer training → P3 site probe → partial finalization with participant bootstrap and CSV/PNG/PDF output.
- Verified progress files, checkpoint selection and output-file structure.
- **No clinical R09 results have been generated.** The test model is a mock, not the official MTDNet architecture, and fake datasets are not real EEG. Real-model compatibility is checked when the user's preflight loads the official pinned model commit.
- Do not mark Reviewer M6 addressed until appropriate real and independent cohorts have been downloaded, channel mapping validated, cross-cohort jobs trained, results inspected and transfer gaps audited.
- The R08/M9 follow-up items are preserved in `R08_PENDING_FOLLOWUPS.md`.
