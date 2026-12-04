"""Final participant-level matched evaluation of newly completed R11 baselines/ablations.
 Group Warsaw-16 and Warsaw-19 separately; never pool different montages.
 Use participant-clustered intervals conditional on fixed R09 partitions; exploratory.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score,accuracy_score,roc_auc_score,brier_score_loss
from common import *


def metric(d):
 y=np.asarray(d.y_true,int);p=np.asarray(d.p1,float)
 if len(y)==0 or len(set(y))<2:return None
 return {'n_participants':len(y),'accuracy':float(accuracy_score(y,p>=.5)),'balanced_accuracy':float(balanced_accuracy_score(y,p>=.5)),'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,np.clip(p,1e-6,1-1e-6)))}

def paired_ci(ours,ref,n=1000,seed=8821):
 """Fast unstratified participant bootstrap; same sampled people in both arms.
 Vectorized multinomial resampling with pairwise AUROC kernel; no repeated sklearn.
 """
 d=ours.merge(ref,on=['dataset_id','participant_id','y_true'],suffixes=('_ours','_ref'),validate='one_to_one')
 if len(d)!=len(ours) or len(d)!=len(ref):raise RuntimeError('Paired participant sets differ: do not estimate effect')
 user=d.rename(columns={'p1_ours':'p1'});base=d.rename(columns={'p1_ref':'p1'});m=metric(user);b=metric(base)
 if not m or not b:return None
 y=d.y_true.to_numpy(int);nsub=len(y);p=d.p1_ours.to_numpy(float);q=d.p1_ref.to_numpy(float)
 rng=np.random.default_rng(seed)
 counts=rng.multinomial(nsub,[1/nsub]*nsub,size=int(n)).astype(float)
 pos=y==1;neg=~pos
 npos=counts[:,pos].sum(axis=1);nneg=counts[:,neg].sum(axis=1)
 valid=(npos>0)&(nneg>0)
 counts=counts[valid];npos=npos[valid];nneg=nneg[valid]
 def scores(probs):
  pred=probs>=.5
  tp=(counts[:,pos]*pred[pos]).sum(axis=1)
  tn=(counts[:,neg]*(~pred[neg])).sum(axis=1)
  bacc=.5*(tp/npos+tn/nneg)
  acc=(counts* (pred==y)).sum(axis=1)/nsub
  # Positive-negative ranking matrix captures ties exactly.
  pp=probs[pos][:,None];qq=probs[neg][None,:]
  kernel=(pp>qq).astype(float)+.5*(pp==qq)
  auc=((counts[:,pos]@kernel)*counts[:,neg]).sum(axis=1)/(npos*nneg)
  return bacc,auc,acc
 u=scores(p);v=scores(q)
 diff=np.column_stack([u[i]-v[i] for i in range(3)])
 out={'reference_bacc':b['balanced_accuracy'],'ours_bacc':m['balanced_accuracy'],'delta_bacc':m['balanced_accuracy']-b['balanced_accuracy'],'reference_auroc':b['auroc'],'ours_auroc':m['auroc'],'delta_auroc':m['auroc']-b['auroc'],'n_participants':nsub,'n_valid_bootstrap':len(diff),'bootstrap_unit':'participant_id','interpretation':'exploratory, conditional on fixed R09 partitions and evaluated participants'}
 if len(diff):
  for i,k in enumerate(('delta_bacc','delta_auroc','delta_accuracy')):
   out[k+'_ci025']=float(np.quantile(diff[:,i],.025))
   out[k+'_ci975']=float(np.quantile(diff[:,i],.975))
 return out

def read_ref(cfg,job_ids,cache):
 r09=resolve_r09(cfg);d=[]
 for j in sorted(set(map(int,job_ids))):
  if j not in cache:
   p=r09/'02_RUNS/P1_WITHIN'/f'job{j:05d}'/'test_predictions.csv'
   if not p.is_file():continue
   z=pd.read_csv(p,dtype={'participant_id':str});cache[j]=z
  if j in cache:
   z=cache[j].copy();z['r09_job_id']=j;d.append(z)
 return pd.concat(d,ignore_index=True) if d else pd.DataFrame()

def aggregate(data,by=['dataset_id','participant_id','y_true']):
 q=data.groupby(by,as_index=False).agg(p1=('p1','mean'),n_repeated_predictions=('p1','size'))
 if q.groupby(['dataset_id','participant_id']).y_true.nunique().gt(1).any():raise RuntimeError('Patient label disagreement across repetitions')
 return q

def source_jobs_from_path(path):
 res=[]
 for f in sorted(path.glob('job*/test_predictions.csv')):
  try:
   data=pd.read_csv(f,dtype={'participant_id':str})
   if not data.empty:res.append(data)
  except Exception as e:print('SKIP invalid baseline CSV',f,e)
 return pd.concat(res,ignore_index=True) if res else pd.DataFrame()

def ablation_frames(root,cfg,jobs):
 frames=[]
 for f in sorted((root/'08_ABLATIONS/02_RUNS').glob('*/job*/test_predictions.csv')):
  variant=f.parent.parent.name
  if not (f.parent/'ABLATED_CONFIG.json').is_file():continue
  conf=jload(f.parent/'ABLATED_CONFIG.json');jid=int(conf['r09_reference_job_id'])
  if jid not in jobs.index:continue
  z=pd.read_csv(f,dtype={'participant_id':str})
  if not {'dataset_id','participant_id','y_true','p1'}.issubset(z):continue
  z['r09_job_id']=jid;z['variant']=variant;z['target']=jobs.loc[jid,'target'];z['ref_n_channels']=len(str(jobs.loc[jid,'channels']).split(','))
  frames.append(z)
 return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--bootstrap',type=int,default=1000);a=ap.parse_args();cfg=jload(a.config);root=outdir(cfg)
 out=root/'09_FINAL';out.mkdir(parents=True,exist_ok=True);jobs,_=read_jobs(cfg);jobs=jobs.set_index('job_id')
 refcache={};rows=[];counts={};
 bl=source_jobs_from_path(root/'02_BASELINES')
 if not bl.empty:
  if 'n_channels' not in bl.columns:
   bl['n_channels']=bl.r09_job_id.map(lambda x:len(str(jobs.loc[int(x),'channels']).split(',')))
  # job IDs, targets and channel counts are saved in our own baseline prediction records.
  for (ds,base,ch),z in bl.groupby(['target','baseline','n_channels']):
   ids=set(z.r09_job_id.astype(int));orig=read_ref(cfg,ids,refcache)
   if orig.empty:continue
   # Retain reference only for the exact same job IDs (matched heldouts).
   a1=aggregate(z.rename(columns={'dataset':'dataset_id'})) if 'dataset_id' not in z else aggregate(z)
   a2=aggregate(orig)
   x=paired_ci(a1,a2,a.bootstrap)
   if x:rows.append({'family':'extended_baseline','dataset':ds,'method':base,'reference_channels':int(ch),'models':len(ids),**x})
  counts['matched_baselines']=len(bl.groupby('r09_job_id'))
 else:counts['matched_baselines']=0
 cofiles=sorted((root/'03_CONFOUNDERS/MODEL_BASELINES').glob('job*/test_predictions.csv'))
 cov=[]
 for f in cofiles:
  d=pd.read_csv(f,dtype={'participant_id':str})
  if not d.empty:cov.append(d)
 if cov:
  cd=pd.concat(cov,ignore_index=True)
  if 'n_channels' not in cd.columns:
   cd['n_channels']=cd.job_id.map(lambda x:len(str(jobs.loc[int(x),'channels']).split(',')))
  for (ds,k,nc),z in cd.groupby(['dataset','covariate','n_channels']):
   ids=set(z.job_id.astype(int));orig=read_ref(cfg,ids,refcache)
   if orig.empty:continue
   d=z.rename(columns={'job_id':'r09_job_id','dataset':'dataset_id'})
   our=aggregate(d);ref=aggregate(orig)
   x=paired_ci(our,ref,a.bootstrap)
   if x:rows.append({'family':'clinical_covariate','dataset':ds,'method':k,'reference_channels':int(nc),'models':len(ids),**x})
  counts['covariates']=len(cov)
 else:counts['covariates']=0
 ab=ablation_frames(root,cfg,jobs)
 if not ab.empty:
  for (ds,variant,k),z in ab.groupby(['target','variant','ref_n_channels']):
   ids=set(z.r09_job_id.astype(int));orig=read_ref(cfg,ids,refcache)
   if orig.empty:continue
   our=aggregate(z);ref=aggregate(orig)
   x=paired_ci(our,ref,a.bootstrap)
   if x:rows.append({'family':'montage_model_ablation','dataset':ds,'method':variant,'reference_channels':int(k),'models':len(ids),**x})
  counts['ablation_jobs']=len(ab.groupby(['variant','r09_job_id']))
 else:counts['ablation_jobs']=0
 df=pd.DataFrame(rows)
 if not df.empty:
  df.sort_values(['family','dataset','method']).to_csv(out/'R11_PARTICIPANT_PAIRED_COMPARISONS.csv',index=False)
  # Plot exploratory CI, one panel per cohort instead of crowded single overview.
  try:
   import matplotlib;matplotlib.use('Agg')
   import matplotlib.pyplot as plt
   for dataset,dat in df.groupby('dataset'):
    dat=dat.reset_index(drop=True);fig,ax=plt.subplots(figsize=(10,max(3,0.38*len(dat)+1)))
    ys=np.arange(len(dat));lo=dat.delta_bacc-dat.delta_bacc_ci025;hi=dat.delta_bacc_ci975-dat.delta_bacc
    ax.errorbar(dat.delta_bacc*100,ys,xerr=np.vstack([lo,hi])*100,fmt='o',capsize=2)
    ax.axvline(0,ls='--',lw=1);ax.set_yticks(ys,[f'{x}: {y}' for x,y in zip(dat.family,dat.method)])
    ax.set_xlabel('Balanced accuracy difference vs matched R09 P1 (percentage points)')
    ax.set_title(f'{dataset} — participant-clustered 95% bootstrap CIs (exploratory)')
    fig.tight_layout();fig.savefig(out/(dataset+'_paired_effects.png'),dpi=170);fig.savefig(out/(dataset+'_paired_effects.pdf'));plt.close(fig)
  except Exception as e:print('Plotting unavailable; CSV still written:',e)
 write(out/'AGGREGATE_STATUS.json',{'status':'COMPLETE_IF_SUBSET' if rows else 'NO_NEW_RESULTS','conditions_summarised':len(rows),'new_results':counts,'warning':'No missing job or external dataset may be represented as a completed analysis; paired CIs conditional on reused R09 subjects, not external generalization.'})
 safe_status(auditdir(cfg),'10_final_aggregate','COMPLETE' if rows else 'NOTHING_TO_AGGREGATE',str(counts))

if __name__=='__main__':main()
