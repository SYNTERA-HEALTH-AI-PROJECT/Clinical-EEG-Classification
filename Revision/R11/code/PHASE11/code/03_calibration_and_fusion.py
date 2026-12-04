"""Participant-clustered calibration, Brier, ECE, fixed pooled probability across repetitions.
 Optional ASEEG EC+EO paired-state score fusion using matched independent participant IDs.
 Fusion is exploratory unless the rule was fixed before examining these participants.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,brier_score_loss
from common import *

def ece(y,p,bins=10):
 z=np.minimum((p*bins).astype(int),bins-1);total=0
 for b in range(bins):
  i=z==b
  if i.any():total+=i.mean()*abs(y[i].mean()-p[i].mean())
 return float(total)

def measures(d):
 y=d.y_true.to_numpy(dtype=int);p=np.clip(d.p1.to_numpy(float),1e-7,1-1e-7)
 return {'n':len(y),'accuracy':float(accuracy_score(y,p>=.5)),'bacc':float(balanced_accuracy_score(y,p>=.5)),'auroc':float(roc_auc_score(y,p)) if len(set(y))>1 else None,'brier':float(brier_score_loss(y,p)),'ece_10':ece(y,p)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--bootstrap',type=int,default=1000);a=ap.parse_args();cfg=jload(a.config)
 r09=resolve_r09(cfg);jobs,_=read_jobs(cfg);by={}
 distinct_channels=jobs[jobs.stage.eq('P1_WITHIN')].groupby('target').channels.nunique().to_dict()
 for _,row in jobs[jobs.stage.eq('P1_WITHIN')].iterrows():
  f=r09/'02_RUNS/P1_WITHIN'/f'job{int(row.job_id):05d}'/'test_predictions.csv'
  if not f.is_file():continue
  z=pd.read_csv(f,dtype={'participant_id':str})
  if {'dataset_id','participant_id','y_true','p1'}.issubset(z):
   z['job_id']=int(row.job_id)
   key=str(row.target) if distinct_channels.get(row.target,0)==1 else f'{row.target}_C{len(str(row.channels).split(chr(44)))}'
   by.setdefault(key,[]).append(z)
 out=outdir(cfg)/'04_CALIBRATION';out.mkdir(parents=True,exist_ok=True)
 rng=np.random.default_rng(10291);report=[];collected={}
 for ds,frames in by.items():
  z=pd.concat(frames,ignore_index=True)
  # Each subject occurs in repeated folds/seeds; do NOT pretend there are 30 x more participants.
  d=z.groupby(['dataset_id','participant_id','y_true'],as_index=False).agg(p1=('p1','mean'),n_repeated_predictions=('p1','size'))
  d.to_csv(out/(ds+'_aggregated.csv'),index=False)
  collected[ds]=d
  point=measures(d)
  ci={k:[] for k in ['accuracy','bacc','auroc','brier','ece_10']}
  for _ in range(a.bootstrap):
   b=d.iloc[rng.integers(0,len(d),len(d))]
   if b.y_true.nunique()<2:continue
   v=measures(b)
   for k in ci:ci[k].append(v[k])
  r={'dataset':ds,**point,'bootstrap_unit':'participant','interpretation':'exploratory reuse of existing R09 OOF predictions'}
  for k,values in ci.items():
   r[k+'_ci025']=float(np.quantile(values,.025)) if values else None
   r[k+'_ci975']=float(np.quantile(values,.975)) if values else None
  report.append(r)
  # Calibration plot bins
  p=d.p1.to_numpy();y=d.y_true.to_numpy();bins=np.linspace(0,1,11);ids=np.minimum(np.digitize(p,bins)-1,9)
  cal=[]
  for bi in range(10):
   mask=ids==bi
   if mask.any():cal.append({'dataset':ds,'bin':bi,'count':int(mask.sum()),'mean_pred':float(p[mask].mean()),'fraction_positive':float(y[mask].mean())})
  pd.DataFrame(cal).to_csv(out/(ds+'_reliability_bins.csv'),index=False)
 if report:pd.DataFrame(report).to_csv(out/'participant_calibration_with_CI.csv',index=False)
 # EC+EO is a *paired-subject exploratory analysis*, not new external validation.
 if 'ASEEG_EC' in collected and 'ASEEG_EO' in collected:
  a1=collected['ASEEG_EC'].rename(columns={'p1':'p_ec','y_true':'y_ec'})
  a2=collected['ASEEG_EO'].rename(columns={'p1':'p_eo','y_true':'y_eo'})
  d=a1.merge(a2,on='participant_id',how='inner',validate='one_to_one')
  if (d.y_ec!=d.y_eo).any():raise RuntimeError('Shared EC/EO IDs have conflicting labels, abort fusion')
  d['y_true']=d.y_ec;d['p1']=(d.p_ec+d.p_eo)/2
  d[['participant_id','y_true','p1','p_ec','p_eo']].to_csv(out/'ASEEG_EC_EO_exploratory_fusion.csv',index=False)
  write(out/'ASEEG_EC_EO_exploratory_fusion.json',{'n_matched_participants':len(d),'scores':measures(d),'no_new_independent_cohort':True,'test_reuse':True,'fusion_rule':'simple mean of existing EC and EO OOF probabilities; not held-out validation'})
 safe_status(auditdir(cfg),'03_calibration','COMPLETE',f'{len(report)} within-cohort calibrations; matched EC/EO exploratory fusion when available')

if __name__=='__main__':main()
