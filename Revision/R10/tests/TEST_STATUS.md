# Local synthetic smoke validation

- `00_preflight_build.py`: PASS with dummy MTDNet and R09 reference job; source SHA and baseline identities checked.
- `05_run_selected.py`: four augmentation models (time reverse, temporal mask, electrode shuffle and all three): COMPLETE.
- Re-running the same training selector: 4/4 SKIPPED, with no duplicate training.
- `02_shap_pair_job.py`: unaugmented model vs electrode-shuffle model, 32/128/512 expected-gradient samples: COMPLETE.
- Re-running paired SHAP: skipped by DONE guard.
- `04_finalize.py`: wrote paired inference CSV, subject-level bootstrap/permutation/Holm table, PDF and PNG figures.
- PDF renderer: 1-page plot rendered, visual inspection performed.

These are **synthetic runtime tests**, not clinical validation on real ADFTD/ASEEG data. The real Drive-generated R09 caches/config and official checkpoint layout were not available inside the test sandbox, so an actual Drive preflight is required before scientific interpretation.
