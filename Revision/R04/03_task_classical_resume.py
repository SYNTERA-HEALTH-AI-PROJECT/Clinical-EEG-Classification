import argparse,ast,gc,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from r04_common import *
def cand(name,n,seed):
 rng=np.random.default_rng(seed);o=[]
 for _ in range(n):
  if name=='bandpower_logreg':o.append({'C':float(10**rng.uniform(-4,4)),'class_weight':None if rng.random()<.5 else 'balanced'})
  elif name=='bandpower_svm':o.append({'C':float(10**rng.uniform(-3,3)),'gamma':float(10**rng.uniform(-4,0)),'class_weight':None if rng.random()<.5 else 'balanced'})
  else:o.append({'n_estimators':int(rng.integers(50,301)),'learning_rate':float(10**rng.uniform(-2,-.7)),'max_depth':int(rng.integers(1,4)),'subsample':float(rng.uniform(.7,1))})
 return o
def build(name,p,seed):
 if name=='bandpower_logreg':return Pipeline([('scale',StandardScaler()),('model',LogisticRegression(C=p['C'],class_weight=p['class_weight'],max_iter=5000,random_state=seed))])
 if name=='bandpower_svm':return Pipeline([('scale',StandardScaler()),('model',SVC(C=p['C'],gamma=p['gamma'],kernel='rbf',probability=True,class_weight=p['class_weight'],random_state=seed))])
 return GradientBoostingClassifier(random_state=seed,**p)
def prob(m,X,K):
 P=m.predict_proba(X);return P[:,1] if K==2 else P
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--task',required=True,choices=TASKS);ap.add_argument('--max-jobs',type=int,default=0);a=ap.parse_args();cfg=load_config(a.config);task=a.task;out=Path(cfg['output_root'])/task/'03_CLASSICAL';ck=out/'checkpoints';ck.mkdir(parents=True,exist_ok=True);done=out/'DONE.json'
 if done.is_file():print('STAGE 03 ALREADY COMPLETE');return
 fp=Path(cfg['output_root'])/task/'02_SIGNAL_FEATURES'/f'{task}_participant_bandpower_entropy_features.csv'
 if not fp.is_file():raise FileNotFoundError(f'Run stage 02 to completion first: {fp}')
 F=pd.read_csv(fp);meta=load_task_metadata(cfg,task);D=meta.merge(F,on='participant_id',validate='one_to_one');features=[c for c in F.columns if c not in ['participant_id','n_windows_featured']];outer=load_outer(cfg,task);inner=load_inner(cfg,task);K=int(D.y.max()+1);trials=int(cfg.get('classical_trials',30));models=['bandpower_logreg','bandpower_svm','bandpower_gb'];jobs=0
 for rep in range(1,11):
  for fold in range(1,6):
   trids,teids=outer_train_test_ids(outer,rep,fold);train=D[D.participant_id.isin(trids)].reset_index(drop=True);test=D[D.participant_id.isin(teids)].reset_index(drop=True);Xtr=train[features].to_numpy(float);ytr=train.y.to_numpy(int);Xte=test[features].to_numpy(float);yte=test.y.to_numpy(int);cv=inner_cv_pairs(inner,rep,fold,train.participant_id.astype(str).tolist())
   for name in models:
    stem=f'rep{rep:02d}_fold{fold}_{name}';mp=ck/f'{stem}_metrics.json';pp=ck/f'{stem}_predictions.csv'
    if mp.is_file() and pp.is_file():continue
    if a.max_jobs and jobs>=a.max_jobs:print('STAGE 03 PARTIAL - max jobs reached; rerun same cell');return
    best=None
    for ti,p in enumerate(cand(name,trials,100000+rep*1000+fold*10)):
     sc=[]
     for itr,iva in cv:
      m=build(name,p,2026+ti);m.fit(Xtr[itr],ytr[itr]);sc.append(compute_metrics(ytr[iva],prob(m,Xtr[iva],K))['balanced_accuracy'])
     score=float(np.mean(sc))
     if best is None or score>best[0]:best=(score,p,ti)
    score,p,ti=best;m=build(name,p,2026+rep*10+fold);m.fit(Xtr,ytr);P=prob(m,Xte,K);met={'task':task,'repeat':rep,'fold':fold,'baseline':name,'inner_balanced_accuracy':score,'params':p,**compute_metrics(yte,P)};mp.write_text(json.dumps(met,indent=2));q=test[['participant_id','y']].copy();q['task']=task;q['repeat']=rep;q['fold']=fold;q['baseline']=name
    if K==2:q['p1']=P
    else:
     for k in range(K):q[f'p{k}']=P[:,k]
    q.to_csv(pp,index=False);jobs+=1;del m;gc.collect();print('saved',stem,flush=True)
 # compile
 expected=10*5*len(models);metrics=list(ck.glob('*_metrics.json'))
 if len(metrics)<expected:print(f'STAGE 03 PARTIAL: {len(metrics)}/{expected} jobs complete. Rerun.');return
 R=pd.DataFrame([json.loads(p.read_text()) for p in sorted(metrics)]);R.to_csv(out/'fold_metrics.csv',index=False);pd.concat([pd.read_csv(p) for p in sorted(ck.glob('*_predictions.csv'))],ignore_index=True).to_csv(out/'predictions.csv',index=False);R.groupby('baseline')[['accuracy','balanced_accuracy','macro_f1','auroc','brier','ece','log_loss']].agg(['mean','std']).to_csv(out/'summary.csv');done.write_text(json.dumps({'status':'COMPLETE','task':task,'jobs':expected},indent=2));print('STAGE 03 COMPLETE')
if __name__=='__main__':main()
