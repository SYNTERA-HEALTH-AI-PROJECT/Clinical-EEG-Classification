"""M3 leakage-controlled single-covariate predictors on the SAME R09 P1 test assignments.
 A covariate is skipped unless independently recorded for >=95% of all train/val/test participants.
 Missing medication/age/duration/retention values are never inferred from diagnosis, EEG cropping or QC.
"""
from __future__ import annotations
import argparse,traceback
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,accuracy_score,brier_score_loss
from common import *
from r09_core import read_manifest,FAMILIES
from r09_reference import assemble

FEATURES=['sex','age','recording_duration_sec','retention_fraction','medication']
MISSING={'','nan','na','n/a','none','unknown','unavailable','not recorded','not available','u','?'}

def valid(x):return str(x).strip().lower() not in MISSING

def collect_participants(rcfg,covfile):
 m=read_manifest(rcfg).drop_duplicates(['dataset_id','participant_id']).copy()
 keys=['dataset_id','participant_id']
 if covfile:
  v=pd.read_csv(covfile,dtype=str).fillna('')
  if not set(keys).issubset(v):raise ValueError('Covariate supplement missing dataset_id, participant_id')
  if v[keys].duplicated().any():raise RuntimeError('Duplicate supplemental participant IDs')
  if not set(map(tuple,v[keys].itertuples(index=False,name=None))).issubset(set(map(tuple,m[keys].itertuples(index=False,name=None)))):raise RuntimeError('Supplement has participant not in verified R09 manifest')
  # Do not trust supplemental values that contradict already existing data.
  overlapping=set(v.columns)&set(m.columns)-set(keys)
  for col in overlapping:
   if v[col].map(valid).any() and m[col].map(valid).any():raise RuntimeError(f'Original and supplement both provide {col}: reconcile independently before CV')
   if not m[col].map(valid).any():m=m.drop(columns=[col])
  m=m.merge(v,on=keys,how='left',validate='one_to_one')
 for col in FEATURES:
  if col not in m:m[col]=''
 return m.set_index(keys)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--supplement',default='');ap.add_argument('--start',type=int,default=1);ap.add_argument('--end',type=int,default=100000);ap.add_argument('--max-jobs',type=int,default=0);a=ap.parse_args();cfg=jload(a.config)
 _,rcfg,_=pick_manifest_config(cfg);jobs,_=read_jobs(cfg);p=collect_participants(rcfg,a.supplement)
 sel=jobs[(jobs.stage=='P1_WITHIN')&(jobs.job_id>=a.start)&(jobs.job_id<=a.end)]
 if a.max_jobs>0:sel=sel.head(a.max_jobs)
 root=outdir(cfg)/'03_CONFOUNDERS/MODEL_BASELINES';root.mkdir(parents=True,exist_ok=True)
 counts={'COMPLETE':0,'SKIPPED':0,'FAILED':0}
 for _,job in sel.iterrows():
  jid=int(job.job_id);folder=root/f'job{jid:05d}';folder.mkdir(parents=True,exist_ok=True)
  done=folder/'DONE.json'
  if done.is_file() and jload(done).get('status')=='COMPLETE':counts['SKIPPED']+=1;continue
  try:
   _,tr,va,te,meta,_=assemble(rcfg,job.to_dict())
   ref=resolve_r09(cfg)/'02_RUNS/P1_WITHIN'/f'job{jid:05d}'/'test_predictions.csv'
   if not ref.is_file():raise FileNotFoundError(f'Original R09 test CSV missing: {ref}')
   expected=pd.read_csv(ref,dtype={'participant_id':str});source=set(zip(expected.dataset_id.astype(str),expected.participant_id.astype(str)))
   if source!=set((str(ds),str(sid)) for ds,sid in te):raise RuntimeError(f'R09 split mismatch {jid}')
   yy=lambda ids:np.array([FAMILIES[job.family][meta.loc[(ds,sid),'diagnosis']] for ds,sid in ids],int)
   ytr,yva,yte=yy(tr),yy(va),yy(te)
   rows=[];preds=[]
   for cov in FEATURES:
    allkeys=tr+va+te
    values=[p.loc[k,cov] for k in allkeys]
    frac=float(np.mean([valid(x) for x in values]))
    if frac<.95:
     rows.append({'job_id':jid,'dataset':job.target,'covariate':cov,'n_channels':len(str(job.channels).split(',')),'status':'UNAVAILABLE','availability':frac,'reason':'<95% explicitly documented; no fabricated values'})
     continue
    if cov!='sex' and cov!='medication':
     n=pd.to_numeric(pd.Series(values),errors='coerce')
     if n.notna().mean()<.95:
      rows.append({'job_id':jid,'dataset':job.target,'covariate':cov,'n_channels':len(str(job.channels).split(',')),'status':'UNAVAILABLE','availability':float(n.notna().mean()),'reason':'Non-numeric or undocumented clinical field'})
      continue
     if n.nunique(dropna=True)<2:
      rows.append({'job_id':jid,'dataset':job.target,'covariate':cov,'n_channels':len(str(job.channels).split(',')),'status':'UNAVAILABLE','availability':frac,'reason':'Constant covariate'})
      continue
     features=n.to_numpy(float).reshape(-1,1);cat=False
    else:
     features=np.asarray(['UNKNOWN' if not valid(v) else str(v).strip() for v in values],dtype=str).reshape(-1,1);cat=True
     if len(set(features[:len(tr),0]))<2:
      rows.append({'job_id':jid,'dataset':job.target,'covariate':cov,'n_channels':len(str(job.channels).split(',')),'status':'UNAVAILABLE','availability':frac,'reason':'No variation in training'})
      continue
    ia=len(tr);ib=ia+len(va);Xtr=features[:ia];Xva=features[ia:ib];Xte=features[ib:]
    best=-float('inf');chosen=None;out_prob=None
    for C in [.01,1,100]:
     prep=OneHotEncoder(handle_unknown='ignore') if cat else Pipeline([('median_train_only',SimpleImputer(strategy='median')),('scale_train_only',StandardScaler())])
     model=Pipeline([('preprocess',prep),('lr',LogisticRegression(C=C,class_weight='balanced',max_iter=2000,random_state=11))]);model.fit(Xtr,ytr)
     v=model.predict_proba(Xva)[:,list(model.classes_).index(1)]
     bc=float(balanced_accuracy_score(yva,(v>=.5).astype(int)))
     if bc>best+1e-12:best=bc;chosen=C;out_prob=model.predict_proba(Xte)[:,list(model.classes_).index(1)]
    pred=(out_prob>=.5).astype(int)
    rows.append({'job_id':jid,'dataset':job.target,'covariate':cov,'n_channels':len(str(job.channels).split(',')),'status':'COMPLETE','availability':frac,'val_selected_C':chosen,'test_accuracy':float(accuracy_score(yte,pred)),'test_bacc':float(balanced_accuracy_score(yte,pred)),'test_auroc':float(roc_auc_score(yte,out_prob)) if len(set(yte))==2 else None,'test_brier':float(brier_score_loss(yte,out_prob))})
    for (ds,sid),truth,prob in zip(te,yte,out_prob):preds.append({'job_id':jid,'dataset':ds,'participant_id':sid,'y_true':int(truth),'p1':float(prob),'covariate':cov,'n_channels':len(str(job.channels).split(','))})
   pd.DataFrame(rows).to_csv(folder/'covariate_models.csv',index=False)
   pd.DataFrame(preds,columns=['job_id','dataset','participant_id','y_true','p1','covariate','n_channels']).to_csv(folder/'test_predictions.csv',index=False)
   write(done,{'status':'COMPLETE','job_id':jid,'dataset':job.target,'models_complete':sum(x['status']=='COMPLETE' for x in rows),'models_unavailable':sum(x['status']=='UNAVAILABLE' for x in rows),'source':'actual documented clinical fields only; train-only preprocessing, validation-only selection'})
   counts['COMPLETE']+=1
  except Exception as e:
   counts['FAILED']+=1
   write(folder/'ERROR.json',{'error':repr(e),'traceback':traceback.format_exc()})
   print('M3 baseline FAILED job',jid,repr(e),flush=True)
  if sum(counts.values())%50==0:print('[M3 COVARIATE PROGRESS]',counts,flush=True)
 safe_status(auditdir(cfg),'02b_confound_baselines','COMPLETE' if counts['FAILED']==0 else 'PARTIAL',str(counts))

if __name__=='__main__':main()
