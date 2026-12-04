"""Matched participant-level spectral, log-Euclidean covariance and trivial baselines, per R09 P1 fold.
 All learned transformations are fitted strictly on R09 train participants; same held-out subjects.
"""
from __future__ import annotations
import argparse,json,math,time,traceback,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.special import xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,accuracy_score,brier_score_loss
from common import *
from r09_core import load_bag,participants,FAMILIES,hseed,write_json
from r09_reference import assemble

BANDS=[(1,4),(4,8),(8,13),(13,30),(30,45)]

def features(X):
 """Spectral features and Log-Euclidean covariance, individually unsupervised (not affine-invariant tangent at mean)."""
 X=np.asarray(X,dtype=np.float32)
 if X.ndim!=3 or X.shape[2]!=128:raise ValueError('Expected N windows x C channels x 128 samples')
 take=np.linspace(0,len(X)-1,min(len(X),96),dtype=int);X=np.asarray(X[take],float)
 f,p=welch(X,fs=128,nperseg=128,noverlap=0,axis=-1)
 total=np.maximum(np.trapezoid(p[:,:,((f>=1)&(f<45))],f[((f>=1)&(f<45))],axis=-1),1e-10)
 spectral=[]
 for a,b in BANDS:
  z=np.trapezoid(p[:,:,(f>=a)&(f<b)],f[(f>=a)&(f<b)],axis=-1)/total
  spectral.extend(np.log(np.maximum(z,1e-8)).mean(axis=0))
  spectral.extend(np.log(np.maximum(z,1e-8)).std(axis=0))
 spectral+=np.log(np.maximum(np.std(X,axis=-1).mean(axis=0),1e-8)).tolist()
 # Normalise each window by its own across-channel amplitude, not across subjects or labels.
 Z=X-X.mean(axis=-1,keepdims=True)
 cov=np.einsum('nct,ndt->ncd',Z,Z,optimize=True)/(X.shape[-1]-1)
 cov=cov.mean(axis=0)
 cov=cov/(max(float(np.trace(cov)),1e-10))
 cov=(cov+cov.T)/2
 ev,U=np.linalg.eigh(cov+np.eye(cov.shape[0])*1e-7)
 logcov=(U*np.log(np.maximum(ev,1e-7)))@U.T
 iu=np.triu_indices(len(logcov));riem=logcov[iu]
 # trace features are strictly per subject: no cohort-wide fit.
 return np.asarray(spectral,np.float32),np.asarray(riem,np.float32)

def feat_file(cfg,ds,sid,ch):
 key=hashlib.sha256(','.join(ch).encode()).hexdigest()[:12]
 return outdir(cfg)/'01_FEATURES'/ds/f'C{len(ch)}_{key}'/(sid.replace('/','_')+'.npz')

def get_feat(cfg,r09cfg,ds,sid,ch):
 p=feat_file(cfg,ds,sid,ch)
 if p.is_file():
  with np.load(p,allow_pickle=False) as a:
   if a['channels'].astype(str).tolist()==list(ch):return a['spectral'],a['riemann']
  raise RuntimeError('Cached features channel-map mismatch '+str(p))
 X=load_bag(r09cfg,ds,sid,ch)
 sp,ri=features(X)
 p.parent.mkdir(parents=True,exist_ok=True)
 temp=p.with_name(p.name+'.tmp.npz');np.savez_compressed(temp,spectral=sp,riemann=ri,channels=np.asarray(ch,dtype=str));temp.replace(p)
 return sp,ri

def models(kind):
 if kind=='spectral_lr' or kind=='logcov_lr':
  return [(f'C={c}',Pipeline([('scale',StandardScaler()),('clf',LogisticRegression(C=c,class_weight='balanced',max_iter=3000,random_state=17))])) for c in (.01,1,100)]
 if kind=='spectral_svm':
  return [(f'C={c}',Pipeline([('scale',StandardScaler()),('clf',SVC(C=c,kernel='rbf',gamma='scale',probability=True,class_weight='balanced',random_state=17))])) for c in (.1,1,10)]
 if kind=='spectral_rf':
  return [(f'depth={d}',RandomForestClassifier(n_estimators=150,max_depth=d,min_samples_leaf=2,class_weight='balanced_subsample',random_state=17,n_jobs=-1)) for d in (3,6,None)]
 raise ValueError(kind)

def score(y,q):
 q=np.asarray(q,float);yp=(q>=.5).astype(int)
 return {'accuracy':float(accuracy_score(y,yp)),'balanced_accuracy':float(balanced_accuracy_score(y,yp)),'auroc':float(roc_auc_score(y,q)) if len(set(y))==2 else None,'brier':float(brier_score_loss(y,q))}

def execute_job(cfg,rcfg,row,participant_tbl):
 import hashlib
 root=outdir(cfg);jid=int(row.job_id);folder=root/'02_BASELINES'/f'job{jid:05d}';folder.mkdir(parents=True,exist_ok=True)
 marker=folder/'DONE.json'
 if marker.is_file():
  d=jload(marker)
  if d.get('status')=='COMPLETE' and d.get('r09_job_id')==jid and d.get('target')==row.target:return 'SKIP_COMPLETE'
 print(f'[R11 BASELINES] {jid} {row.target} {row.channels[:42]}',flush=True)
 channels,tr,va,te,meta,provenance=assemble(rcfg,row.to_dict())
 # Essential: reconstructed split MUST match the original R09 heldout people;
 # otherwise this is not a fair paired baseline even if five-fold CV ran.
 original=resolve_r09(cfg)/'02_RUNS/P1_WITHIN'/f'job{jid:05d}'/'test_predictions.csv'
 if not original.is_file():raise FileNotFoundError(f'Reference R09 heldout predictions absent: {original}')
 ref=pd.read_csv(original,dtype={'participant_id':str})
 actual=set((str(ds),str(sid)) for ds,sid in te)
 expected=set(zip(ref.dataset_id.astype(str),ref.participant_id.astype(str)))
 if actual!=expected:raise RuntimeError(f'CRITICAL SPLIT MISMATCH R09 job {jid}: assembled {len(actual)} ids vs original {len(expected)}; do not benchmark on different folds')
 ids=list(dict.fromkeys(tr+va+te));feat={}
 for i,(ds,sid) in enumerate(ids,1):
  try:s,r=get_feat(cfg,rcfg,ds,sid,channels)
  except Exception as e:raise RuntimeError(f'Feature extraction failed for {ds}/{sid}: {e}') from e
  feat[(ds,sid)]=(s,r)
 labels=FAMILIES[str(row.family)]
 y=lambda arr:np.asarray([labels[str(meta.loc[(ds,sid),'diagnosis'])] for ds,sid in arr],int)
 ytr,yva,yte=y(tr),y(va),y(te)
 if min(np.bincount(ytr,minlength=2))<2:raise RuntimeError('Both classes required in train')
 if min(np.bincount(yva,minlength=2))<1:raise RuntimeError('Both classes required in validation')
 preds=[];stats=[]
 for kind in ['majority','spectral_lr','spectral_svm','spectral_rf','logcov_lr']:
  if kind=='majority':
   p1=float(np.mean(ytr));qva=np.full(len(yva),p1);qte=np.full(len(yte),p1)
   chosen='train_class_frequency'
  else:
   z='riemann' if kind.startswith('logcov') else 'spectral';ix=1 if z=='riemann' else 0
   Xtr=np.stack([feat[k][ix] for k in tr]); Xva=np.stack([feat[k][ix] for k in va]); Xte=np.stack([feat[k][ix] for k in te]);
   best=-float('inf');chosen=None;qte=None;qva=None
   for name,mdl in models(kind):
    mdl.fit(Xtr,ytr)
    q=mdl.predict_proba(Xva)[:,list(mdl.classes_).index(1)]
    b=score(yva,q)['balanced_accuracy']
    if b>best+1e-12:
     best=b;chosen=name;qva=q;qte=mdl.predict_proba(Xte)[:,list(mdl.classes_).index(1)]
  for (ds,sid),truth,prob in zip(te,yte,qte):preds.append({'r09_job_id':jid,'dataset':ds,'target':row.target,'participant_id':sid,'y_true':int(truth),'p1':float(prob),'baseline':kind,'n_channels':len(channels)})
  met=score(yte,qte)
  stats.append({'r09_job_id':jid,'target':row.target,'baseline':kind,'n_channels':len(channels),'n_train':len(tr),'n_val':len(va),'n_test':len(te),'selection':'validation_only_balanced_accuracy','tuned_choice':chosen,**met})
 pd.DataFrame(preds).to_csv(folder/'test_predictions.csv',index=False)
 pd.DataFrame(stats).to_csv(folder/'metrics.csv',index=False)
 write(marker,{'status':'COMPLETE','r09_job_id':jid,'target':row.target,'fold':int(row.fold),'repeat':int(row['repeat']),'seed':int(row.seed),'n_baselines':len(stats),'model_reference_selection':'R09 identical validation participants; no test-tuning','note':'Per-subject handcrafted features, not frozen MTDNet representations'})
 return 'COMPLETE'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--start',type=int,default=1);ap.add_argument('--end',type=int,default=100000);ap.add_argument('--datasets',default='ALL');ap.add_argument('--max-jobs',type=int,default=0);ap.add_argument('--fail-fast',action='store_true');a=ap.parse_args();cfg=jload(a.config)
 _,rcfg,_=pick_manifest_config(cfg);jobs,_=read_jobs(cfg);people=participants(rcfg)
 todo=jobs[(jobs.stage=='P1_WITHIN')&(jobs.job_id>=a.start)&(jobs.job_id<=a.end)]
 if a.datasets!='ALL':todo=todo[todo.target.isin([x.strip() for x in a.datasets.split(',')])]
 if a.max_jobs>0:todo=todo.head(a.max_jobs)
 counters={'COMPLETE':0,'SKIP_COMPLETE':0,'FAILED':0};root=outdir(cfg)
 for idx,row in todo.iterrows():
  try:r=execute_job(cfg,rcfg,row,people);counters[r]+=1
  except Exception as e:
   counters['FAILED']+=1
   f=root/'02_BASELINES'/f'job{int(row.job_id):05d}';f.mkdir(parents=True,exist_ok=True)
   write(f/'ERROR.json',{'error':repr(e),'traceback':traceback.format_exc(),'job_id':int(row.job_id)})
   print(f'[BASELINE FAILED] {row.job_id}: {e}',flush=True)
   if a.fail_fast:raise
  if sum(counters.values())%10==0:print('PROGRESS:',counters,flush=True)
 safe_status(auditdir(cfg),'01_baselines','COMPLETE' if counters['FAILED']==0 else 'PARTIAL',str(counters),**counters)
 if counters['FAILED'] and a.fail_fast:raise RuntimeError('Baseline jobs failed')

if __name__=='__main__':main()
