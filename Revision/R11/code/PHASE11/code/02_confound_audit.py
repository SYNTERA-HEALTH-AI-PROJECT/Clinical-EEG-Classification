"""M3 covariate completeness and participant-level descriptive/stratified controls.
 Never fills missing age/medication/duration/retention with manufactured values.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from common import *
from r09_core import read_manifest,read_registry

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--supplement',default='');a=ap.parse_args();cfg=jload(a.config);_,r,_=pick_manifest_config(cfg)
 m=read_manifest(r,active_only=False);p=m.drop_duplicates(['dataset_id','participant_id']).copy()
 extras=['sex','age','medication','recording_duration_sec','retention_fraction','MMSE','site']
 # Optional user-verified covariates. Cannot retroactively claim availability from unlinked R04 demographics.
 if a.supplement:
  z=pd.read_csv(a.supplement,dtype=str).fillna('')
  req={'dataset_id','participant_id'}
  if not req.issubset(z):raise ValueError('Supplement requires dataset_id and participant_id')
  if z[list(req)].duplicated().any():raise ValueError('Duplicate participant keys in supplemental covariates')
  if not set(z[list(req)].itertuples(index=False,name=None)).issubset(set(p[['dataset_id','participant_id']].itertuples(index=False,name=None))):raise RuntimeError('Unexpected subject in supplement: possible participant-ID mismatch')
  for col in z.columns:
   if col in extras and col in p.columns and p[col].astype(str).str.strip().ne('').any():
    raise RuntimeError(f'Cannot silently overwrite existing clinical column {col}; first reconcile original source')
  p=p.merge(z,on=['dataset_id','participant_id'],how='left',validate='one_to_one',suffixes=('','_supplement'))
 out=outdir(cfg)/'03_CONFOUNDERS';out.mkdir(parents=True,exist_ok=True)
 rows=[];demos=[]
 for ds,q in p.groupby('dataset_id'):
  for label,b in q.groupby('diagnosis'):
   rec={'dataset':ds,'diagnosis':label,'n_participants':int(len(b))}
   for k in extras:
    name=k if k in p else k+'_supplement'
    if name in b:
     v=b[name].astype(str).replace(['nan','NaN','NA','n/a','None','unknown','Unknown'],'').str.strip()
     rec[k+'_available']=int(v.ne('').sum())
     if k in ('age','recording_duration_sec','retention_fraction','MMSE'):
      n=pd.to_numeric(v,errors='coerce')
      rec[k+'_median']=float(n.median()) if n.notna().any() else None
    else:rec[k+'_available']=0
   demos.append(rec)
  for k in extras:
   col=k if k in q else k+'_supplement'
   n=int(q[col].astype(str).str.strip().replace('nan','').ne('').sum()) if col in q else 0
   rows.append({'dataset':ds,'covariate':k,'participants':len(q),'available':n,'missing':len(q)-n,'status':'AVAILABLE' if n==len(q) else ('PARTIAL' if n else 'MISSING')})
 pd.DataFrame(rows).to_csv(out/'covariate_completeness.csv',index=False)
 pd.DataFrame(demos).to_csv(out/'demographics_by_diagnosis.csv',index=False)
 # Subject-level stratified AUROC of already trained R09 model predictions.
 r09=resolve_r09(cfg);jobs,_=read_jobs(cfg);rr=[]
 for _,row in jobs.loc[jobs.stage.eq('P1_WITHIN')].iterrows():
  f=r09/'02_RUNS/P1_WITHIN'/f'job{int(row.job_id):05d}'/'test_predictions.csv'
  if not f.is_file():continue
  z=pd.read_csv(f,dtype={'participant_id':str})
  if not {'participant_id','y_true','p1','dataset_id'}.issubset(z):continue
  z['r09_job_id']=int(row.job_id)
  z['evaluation_condition']=str(row.target)+'_C'+str(len(str(row.channels).split(',')))
  rr.append(z)
 if rr:
  pred=pd.concat(rr,ignore_index=True)
  pp=p[['dataset_id','participant_id','sex']].copy()
  pred=pred.merge(pp,on=['dataset_id','participant_id'],how='left',validate='many_to_one')
  items=[]
  for (ds,condition,sex),g in pred.groupby(['dataset_id','evaluation_condition','sex'],dropna=False):
   if str(sex).strip().lower() in ('','unknown','nan'):continue
   # aggregate repeated predictions per subject before AUROC
   v=g.groupby(['participant_id','y_true'],as_index=False).p1.mean()
   if v.y_true.nunique()!=2:auc=None
   else:auc=float(roc_auc_score(v.y_true,v.p1))
   items.append({'dataset':ds,'condition':condition,'sex':sex,'participants':len(v),'sz_or_ad':int(v.y_true.sum()),'auroc':auc,'status':'DESCRIPTIVE_EXISTING_TEST_PREDICTIONS'})
  pd.DataFrame(items).to_csv(out/'r09_sex_stratified_auroc.csv',index=False)
 missing=pd.DataFrame(rows);flags=missing[missing.status.ne('AVAILABLE')]
 safe_status(auditdir(cfg),'02_confounds','COMPLETE_WITH_DATA_LIMITATIONS',f'Covariate audit for {len(p)} unique cohort-participant pairs; {len(flags)} incompletely available cohort/covariate combinations',missing_count=len(flags))
 print('Do not label missing medication or age as negative, zero, or normal.',flush=True)

if __name__=='__main__':main()
