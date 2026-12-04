import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from r04_common import *
def aggregate(task,d):
 rows=[]
 for (rep,seed),g in d.groupby(['repeat','seed']):
  if g.participant_id.duplicated().any():raise RuntimeError('Duplicate PD participant')
  rows.append(g.copy())
 return pd.concat(rows,ignore_index=True)
def score(task,g):
 if task.startswith('ASEEG_') or task=='ADFTD_BINARY':P=g.p1.to_numpy(float) if 'p1' in g else g.mean_probability.to_numpy(float)
 else:P=g[['p0','p1','p2']].to_numpy(float)
 return compute_metrics(g.y.to_numpy(int),P)
def matched(meta,rng):
 ids=[]
 for sx in meta.sex.dropna().unique():
  gs=[g for _,g in meta[meta.sex==sx].groupby('diagnosis')]
  if len(gs)<2:continue
  n=min(len(g) for g in gs)
  for g in gs:ids.extend(rng.choice(g.participant_id.to_numpy(),size=n,replace=False).tolist())
 return sorted(set(ids))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--task',required=True,choices=TASKS);a=ap.parse_args();cfg=load_config(a.config);task=a.task;out=Path(cfg['output_root'])/task/'04_CONFOUND';out.mkdir(parents=True,exist_ok=True);done=out/'DONE.json'
 if done.is_file():print('STAGE 04 ALREADY COMPLETE');return
 meta=load_task_metadata(cfg,task)
 if meta.sex.isna().any():
  (out/'UNAVAILABLE.json').write_text(json.dumps({'task':task,'reason':'sex missing for one or more participants'},indent=2));done.write_text(json.dumps({'status':'COMPLETE_WITH_UNAVAILABLE_SEX','task':task}));print('STAGE 04 sex analyses unavailable');return
 d=load_r03_pd_predictions(cfg,task)
 if task.startswith('ASEEG_') and 'mean_probability' in d.columns:d['p1']=d.mean_probability
 q=aggregate(task,d).merge(meta[['participant_id','sex','diagnosis','y']],on='participant_id',how='left',suffixes=('','_meta'));q['y']=q['y'].fillna(q.get('y_meta')).astype(int)
 sex=[]
 for (rep,seed,sx),g in q.groupby(['repeat','seed','sex']):
  if g.y.nunique()<2:continue
  sex.append({'task':task,'repeat':rep,'seed':seed,'sex':sx,**score(task,g)})
 S=pd.DataFrame(sex);S.to_csv(out/'sex_stratified_metrics.csv',index=False)
 if len(S):S.groupby('sex')[['accuracy','balanced_accuracy','macro_f1','auroc']].agg(['mean','std']).to_csv(out/'sex_stratified_summary.csv')
 obs=np.mean([score(task,g)['balanced_accuracy'] for _,g in q.groupby(['repeat','seed'])]);rng=np.random.default_rng(20261025);unique=meta[['participant_id','y','sex']].copy();null=[];draws=int(cfg.get('permutation_draws',1000))
 for b in range(draws):
  yp=unique.y.to_numpy().copy()
  for sx in unique.sex.unique():
   ix=np.where(unique.sex.to_numpy()==sx)[0];yp[ix]=rng.permutation(yp[ix])
  mp=dict(zip(unique.participant_id,yp));vals=[]
  for _,g in q.groupby(['repeat','seed']):
   z=g.copy();z['y']=z.participant_id.map(mp).astype(int);vals.append(score(task,z)['balanced_accuracy'])
  null.append(float(np.mean(vals)))
 pd.DataFrame({'null_mean_balanced_accuracy':null}).to_csv(out/'within_sex_permutation_null.csv',index=False);p=(1+sum(v>=obs for v in null))/(draws+1);pd.DataFrame([{'task':task,'observed_mean_balanced_accuracy':obs,'draws':draws,'permutation_p':p}]).to_csv(out/'within_sex_permutation_summary.csv',index=False)
 vals=[];mdraws=int(cfg.get('matched_draws',1000))
 for b in range(mdraws):
  ids=matched(meta,rng);per=[]
  for _,g in q[q.participant_id.isin(ids)].groupby(['repeat','seed']):
   if g.y.nunique()>=2:per.append(score(task,g)['balanced_accuracy'])
  vals.append({'draw':b,'n_participants':len(ids),'mean_balanced_accuracy':float(np.mean(per)) if per else np.nan})
 M=pd.DataFrame(vals);M.to_csv(out/'sex_matched_subsample.csv',index=False);pd.DataFrame([{'task':task,'draws':mdraws,'median_n':M.n_participants.median(),'mean_balanced_accuracy':M.mean_balanced_accuracy.mean(),'p025':M.mean_balanced_accuracy.quantile(.025),'p975':M.mean_balanced_accuracy.quantile(.975)}]).to_csv(out/'sex_matched_summary.csv',index=False);done.write_text(json.dumps({'status':'COMPLETE','task':task},indent=2));print('STAGE 04 COMPLETE')
if __name__=='__main__':main()
