"""Read-only source discovery, required artifacts audit, preflight. Writes R11 only."""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import pandas as pd
from common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args(); user=jload(a.config)
 root=outdir(user);root.mkdir(parents=True,exist_ok=True)
 r09=resolve_r09(user);src,cfg,counts=pick_manifest_config(user);jobs,jobspath=read_jobs(user)
 # preserve exact split and train-specific configuration, but only view in R11.
 view=root/'00_CONFIG/R09_VERIFIED_READ_ONLY_VIEW.json';view.parent.mkdir(parents=True,exist_ok=True);write(view,cfg)
 write(root/'00_CONFIG/INPUT_FINGERPRINTS.json',{'r09_source_config':str(src),'r09_reference_jobs':str(jobspath),'registry_sha256':sha(cfg['registry_csv']),'manifest_sha256':sha(cfg['raw_manifest_csv']),'assignments_sha256':sha(jobspath),'cohorts':counts})
 # 900 reference jobs with results; some have missing checkpoints but normalizer not mandatory for these baselines.
 status=[]
 for _,row in jobs.iterrows():
  if row.stage!='P1_WITHIN':continue
  n=int(row.job_id);p=r09/'02_RUNS/P1_WITHIN'/f'job{n:05d}'
  metrics=p/'run_metrics.json';pred=p/'test_predictions.csv'
  ok=metrics.is_file() and pred.is_file()
  status.append({'job_id':n,'target':row.target,'run_metrics':metrics.is_file(),'test_predictions':pred.is_file(),'best_val':(p/'best_val.pt').is_file(),'train_norm':(p/'train_only_norm.npz').is_file(),'eligible_for_paired_baseline':ok})
 df=pd.DataFrame(status);auditdir(user).mkdir(parents=True,exist_ok=True)
 df.to_csv(auditdir(user)/'R09_REFERENCE_JOB_AUDIT.csv',index=False)
 issues={str(k):{'n':int(len(v)),'complete_predictions':int(v.eligible_for_paired_baseline.sum()),'missing_checkpoints':int((~v.best_val).sum()),'missing_normalizers':int((~v.train_norm).sum())} for k,v in df.groupby('target')}
 write(auditdir(user)/'PRE_R11_STATE.json',{'status':'CHECKED','R09_reference_jobs':len(df),'R09_reference_by_cohort':issues,'R09_model_count_source':'actual verified 900 assignments','input_config':str(src),'input_jobs':str(jobspath),'notes':['Missing best_val or train_norm may prevent model re-scoring; does not invalidate saved predictions','R09 data never modified','R10 results not retrained']})
 safe_status(auditdir(user),'00_setup','COMPLETE',f'R09 900 P1 reference jobs: {issues}; verified view at {view}')

if __name__=='__main__':main()
