#!/usr/bin/env python3
"""Reproducible, participant-paired, diagnosis-stratified bootstrap for R13.
Primary: compute metrics in each (repeat,seed) out-of-fold run, then mean across six runs.
Secondary: average each participant's six probabilities first, then calculate metrics.
Resampling: shared participant indices within diagnosis for both models and all runs.
"""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).parent
p=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'output/FAIR_REDUCED_OOF_PREDICTIONS.csv'
out=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'reanalysis'
out.mkdir(parents=True,exist_ok=True)
NBOOT=5000;SEED=20261205
D=pd.read_csv(p,dtype={'participant_id':str});mods=['MTDNet','EEGNet']
ids=sorted(D.participant_id.unique()); labs=D.groupby('participant_id').y_true.first().reindex(ids).to_numpy(int)
assert len(ids)==101 and (labs==0).sum()==50 and (labs==1).sum()==51
runs=sorted(set(zip(D['repeat'],D['seed'])))
assert len(runs)==6 and len(D)==2*6*101
probs=np.empty((2,6,101))
for m,mod in enumerate(mods):
 for r,(rep,seed) in enumerate(runs):
  x=D[(D.model==mod)&(D.repeat==rep)&(D.seed==seed)]
  assert len(x)==101 and x.participant_id.nunique()==101
  assert np.array_equal(x.set_index('participant_id').reindex(ids).y_true.to_numpy(int),labs)
  probs[m,r]=x.set_index('participant_id').reindex(ids).p1.to_numpy(float)
idx0=np.flatnonzero(labs==0); idx1=np.flatnonzero(labs==1)
N0=len(idx0);N1=len(idx1)
assert len(set(ids))==101
rng=np.random.default_rng(SEED)
i0=rng.integers(0,N0,size=(NBOOT,N0))
i1=rng.integers(0,N1,size=(NBOOT,N1))
w0=np.zeros((NBOOT,N0),int); w1=np.zeros((NBOOT,N1),int)
for b in range(NBOOT):
 w0[b]=np.bincount(i0[b],minlength=N0)
 w1[b]=np.bincount(i1[b],minlength=N1)

def weighted_auc(P):
 # P: n-models x n-runs x n-id, output nboot x nmodel x nruns
 mat=(P[:,:,idx1,None]>P[:,:,None,idx0]).astype(float)
 mat+=.5*(P[:,:,idx1,None]==P[:,:,None,idx0])
 # matrix nmodel x nruns x 51 x 50
 return np.einsum('bi,mrij,bj->bmr',w1,mat,w0,optimize=True)/(N1*N0)

def bootstrap(P,mode):
 # P: model x run x id ; if secondary run dimension=1
 pred=P>=.5
 tpr=np.einsum('bi,mri->bmr',w1,pred[:,:,idx1].astype(float),optimize=True)/N1
 tnr=np.einsum('bi,mri->bmr',w0,(~pred[:,:,idx0]).astype(float),optimize=True)/N0
 scores={
 'BAcc':(tpr+tnr)/2,
 'Accuracy':(N1*tpr+N0*tnr)/(N0+N1),
 'AUROC':weighted_auc(P),
 'Brier score':(np.einsum('bi,mri->bmr',w1,(1-P[:,:,idx1])**2,optimize=True)+np.einsum('bi,mri->bmr',w0,P[:,:,idx0]**2,optimize=True))/(N0+N1)
 }
 # point scores computed directly from entire participant sample, equal class resampling weights
 points={}
 for metric in scores:
  vals=[]
  for m in range(2):
   v=[]
   for r in range(P.shape[1]):
    z=P[m,r]
    if metric=='BAcc': value=.5*(((z[idx1]>=.5).mean())+((z[idx0]<.5).mean()))
    elif metric=='Accuracy': value=((z>=.5)==labs).mean()
    elif metric=='AUROC': value=roc_auc_score(labs,z)
    else: value=np.mean((z-labs)**2)
    v.append(value)
   vals.append(float(np.mean(v)))
  points[metric]=vals
 records=[]
 for metric,boots in scores.items():
  a=boots.mean(axis=2) # 5000 x model
  contrast=a[:,0]-a[:,1]
  lo,hi=np.quantile(contrast,[.025,.975])
  records.append({'aggregation':mode,'metric':metric,'MTDNet':points[metric][0], 'EEGNet':points[metric][1],
      'MTDNet_minus_EEGNet':points[metric][0]-points[metric][1], 'paired_ci95_low':float(lo), 'paired_ci95_high':float(hi),
      'bootstrap_resamples':NBOOT,'bootstrap_seed':SEED,'n_participants':101,'n_runs':P.shape[1]})
 return records
rows=bootstrap(probs,'primary_mean_of_six_run_metrics')+bootstrap(probs.mean(axis=1,keepdims=True),'secondary_mean_of_six_probabilities')
res=pd.DataFrame(rows);res.to_csv(out/'R13_FINAL_PRIMARY_AND_SENSITIVITY_5000.csv',index=False,float_format='%.10f')
runrows=[]
for r,(rep,seed) in enumerate(runs):
 for m,mod in enumerate(mods):
  z=probs[m,r]
  runrows.append({'repeat':rep,'seed':seed,'model':mod,'BAcc':.5*((z[idx1]>=.5).mean()+(z[idx0]<.5).mean()),'AUROC':roc_auc_score(labs,z),'Accuracy':((z>=.5)==labs).mean(),'Brier score':np.mean((z-labs)**2)})
pd.DataFrame(runrows).to_csv(out/'R13_SIX_RUN_METRICS.csv',index=False)
(out/'R13_REANALYSIS_METHOD.json').write_text(json.dumps({'bootstrap_resamples':NBOOT,'seed':SEED,'bootstrap':'paired, diagnosis-stratified participant resampling (identical draws for both models and all repeats/seeds)','CI':'percentile 2.5/97.5%','classification_threshold':0.5,'primary':'mean six individual-run metrics','secondary':'average probabilities across six runs before metrics','input':str(p)},indent=2))
print(res.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
