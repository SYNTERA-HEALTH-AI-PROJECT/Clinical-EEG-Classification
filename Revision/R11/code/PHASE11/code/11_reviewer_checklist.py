"""Evidence-aware reviewer compliance summary. Never automatically equates a finished ZIP with a closed reviewer concern."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=jload(a.config);root=outdir(cfg)
 base=list((root/'02_BASELINES').glob('job*/DONE.json')) if (root/'02_BASELINES').is_dir() else []
 base_n=sum(jload(f).get('status')=='COMPLETE' for f in base)
 cov=list((root/'03_CONFOUNDERS/MODEL_BASELINES').glob('job*/DONE.json')) if (root/'03_CONFOUNDERS/MODEL_BASELINES').is_dir() else []
 cov_n=sum(jload(f).get('status')=='COMPLETE' for f in cov)
 ext=list((root/'06_EXTERNAL_HOLDOUT').glob('*/ONE_SHOT_EVALUATION.json')) if (root/'06_EXTERNAL_HOLDOUT').is_dir() else []
 holdout_families=set()
 for f in ext:
  q=jload(f);ds=q.get('dataset_id');holdout_families.add('AD' if 'AD' in str(ds).upper() else 'SZ' if 'SZ' in str(ds).upper() else 'UNKNOWN')
 pooled=list((root/'06_POOLED_LODO/02_RUNS').glob('job*/run_metrics.json')) if (root/'06_POOLED_LODO/02_RUNS').is_dir() else []
 raw_f=root/'00_AUDIT/04_adftd_raw_qc.json';raw_status=jload(raw_f).get('status') if raw_f.is_file() else 'NOT_CHECKED'
 info=[
  ('M1','CORE_DONE','Leakage 4 datasets with participant-clustered R10.5 CI; do not retrain'),
  ('M2','PARTIAL' if base_n<900 else 'EXTENDED_CLASSICAL_DONE_BUT_MAJOR_FAMILIES_OPEN',f'{base_n}/900 same-fold expanded classical baseline jobs; attention/MIL/pretrained roster not implemented'),
  ('M3','PARTIAL',f'{cov_n}/900 covariate job reports; missing clinical metadata cannot be imputed; R04 within-sex analysis exists'),
  ('M4','CRITICAL_OPEN' if not ext else 'EXTERNAL_EVAL_DONE_BUT_PREREGISTRATION_UNVERIFIED',f'{len(ext)} independent candidate external cohort scores; genuine untouched status and prospective public registration require independent evidence'),
  ('M5','CORE_DONE','R05 repeated CV, LOSO, balanced and two-stage done; FTD poor recall remains a limitation'),
  ('M6','CRITICAL_OPEN' if not pooled else 'PARTIAL_EXTERNAL_P3',f'{len(pooled)} pooled multi-cohort runs; R09 Warsaw/Moscow P2+site done; separate external AD and SZ cohort evidence required'),
  ('M7','PARTIAL_RAW_BLOCKED' if raw_status!='COMPLETE' else 'THRESHOLD_AUDIT_DONE_RAW_FACTORIAL_STILL_OPEN','R06 2x2 QC + alpha complete; native ASEEG500Hz absent and original ADFTD raw modeling not completed'),
  ('M8','CORE_DONE_LIMITED','R07 attribution multi-method and R10 paired no-shuffle SHAP done; model-sensitivity/physical interpretation limitations'),
  ('M9','PARTIAL_CONFIG_DISCREPANCY','MTDNet & EEGNet counts/profiles measured 4 tasks; published and reproduced official MTDNet configuration discrepancy remains'),
  ('M10','CORE_DONE_SCOPED','ADFTD binary/ASEEG EC/EO matched 30 epoch augmentation analyses done; three-class optional unless claim across all tasks'),
  ('M11','PARTIAL_RELEASE_PENDING','Local hashes and fold/config provenance prepared; public DOI/code release and verified electrode map absent'),
  ('M12','DEFERRED_AT_USER_REQUEST','No manuscript editing in R11; write after all feasible validation work is reviewed')
 ]
 rows=[{'issue':k,'status':status,'evidence_remaining':detail} for k,status,detail in info]
 out=root/'09_FINAL';out.mkdir(parents=True,exist_ok=True)
 pd.DataFrame(rows).to_csv(out/'R11_REVIEWER_M1_M12_CHECKLIST.csv',index=False)
 write(out/'R11_REVIEWER_M1_M12_CHECKLIST.json',rows)
 safe_status(auditdir(cfg),'11_reviewer_checklist','COMPLETE','M1..M12 evidence matrix generated; missing data and public archiving cannot be manufactured')

if __name__=='__main__':main()
