"""M4/M6 prospective external cohort scoring; fail closed without independent raw files.
 Protocol: lock *model, norm and manifest* first; score once; no tuning on external labels.
 No script can prove retroactive OSF registration or that researchers never inspected a cohort.
"""
from __future__ import annotations
import argparse,hashlib,datetime,traceback,os
from pathlib import Path
import numpy as np
import pandas as pd
from common import *
from r09_core import (parse_channels,normchan,read_registry,load_signal,signal_windows,load_repo_model,
                        group_metrics,ci_bootstrap)

REQUIRED=['dataset_id','independence_group','participant_id','diagnosis','filepath','channels','input_layout','unit','sfreq']

def manifest_load(cfg,path):
 p=Path(path)
 if not p.is_file():raise FileNotFoundError(p)
 df=pd.read_csv(p,dtype=str).fillna('')
 if not set(REQUIRED).issubset(df.columns):raise ValueError('Missing external manifest fields: '+str(set(REQUIRED)-set(df.columns)))
 if df.empty:raise ValueError('Empty external manifest')
 if df.dataset_id.nunique()!=1 or df.independence_group.nunique()!=1:raise ValueError('One independent dataset/group per external manifest')
 if df.participant_id.duplicated().any():raise RuntimeError('Each external participant may appear only once: merge multiple recordings first or run a validated aggregation procedure')
 if (df[REQUIRED].astype(str).apply(lambda x:x.str.strip()).eq('').any()).any():raise ValueError('Blank required fields in external manifest')
 groups=set(df.diagnosis);family='SZ' if groups=={'SZ','HC'} else 'AD' if groups=={'AD','HC'} else None
 if family is None:raise ValueError(f'Only independent binary HC/SZ or HC/AD allowed; got {groups}')
 # Existing cohorts cannot be relabeled untouched.
 _,r,_=pick_manifest_config(cfg)
 existing=set(read_registry(r).independence_group.astype(str))
 group=df.independence_group.iloc[0]
 if group in existing:raise RuntimeError(f'Target group {group} already in R09. This is NOT untouched external testing.')
 for q in df.filepath:
  p2=Path(q)
  if not p2.is_file():raise FileNotFoundError(p2)
  try:p2.resolve().relative_to(Path(cfg['source_root']).resolve())
  except ValueError:raise RuntimeError(f'External inputs must be staged under ASEEG ({cfg["source_root"]}): {p2}')
 return df,family

def source_selection(cfg,frame,family,r09cfg):
 r09=resolve_r09(cfg);jobs,_=read_jobs(cfg);target_channels=parse_channels(frame.iloc[0].channels)
 # Fail closed for inconsistent or unverified input montage.
 if not all(parse_channels(s)==target_channels for s in frame.channels):raise ValueError('External channel order varies between participants; explicit per-record mapping required')
 if len(target_channels)!=len(set(target_channels)):raise ValueError('Duplicate channel names in manifest')
 if any(c.startswith('Ch') for c in target_channels):raise RuntimeError('Anonymous electrode labels cannot support external anatomical harmonization')
 registered=read_registry(r09cfg).set_index('dataset_id')
 compatible=[]
 for _,row in jobs[(jobs.stage=='P1_WITHIN')&(jobs.family==family)].sort_values('job_id').iterrows():
  ds=str(row.target)
  if ds not in registered.index or not bool(registered.loc[ds,'channel_verified']):continue
  wanted=parse_channels(row.channels)
  if not set(wanted).issubset(set(target_channels)):continue
  folder=r09/'02_RUNS/P1_WITHIN'/f'job{int(row.job_id):05d}'
  if not all((folder/n).is_file() for n in ['best_val.pt','train_only_norm.npz','run_metrics.json']):continue
  meta=jload(folder/'run_metrics.json')
  if meta.get('status')!='COMPLETE' or meta.get('target')!=ds:continue
  compatible.append((int(row.job_id),ds,wanted,folder))
 if not compatible:raise RuntimeError('No R09 P1 model with strict saved weights+normalizer and verified shared electrode montage. Do not guess/reorder channels.')
 # Deterministic selection, NOT external-label tuning.
 return compatible[0]

def lock(cfg,manifest,registration=''):
 frame,family=manifest_load(cfg,manifest);_,r09cfg,_=pick_manifest_config(cfg)
 job,ds,wanted,folder=source_selection(cfg,frame,family,r09cfg)
 cohort=frame.dataset_id.iloc[0];d=outdir(cfg)/'06_EXTERNAL_HOLDOUT'/cohort;d.mkdir(parents=True,exist_ok=True)
 lockfile=d/'LOCK_BEFORE_SCORING.json'
 inputs={'dataset_id':cohort,'independence_group':frame.independence_group.iloc[0],'n_participants':len(frame),'diagnoses':sorted(set(frame.diagnosis)),'source_model_dataset':ds,'source_r09_job':job,'source_checkpoint':str(folder/'best_val.pt'),'source_checkpoint_sha256':sha(folder/'best_val.pt'),'source_normalization':str(folder/'train_only_norm.npz'),'source_normalization_sha256':sha(folder/'train_only_norm.npz'),'external_manifest':str(Path(manifest).resolve()),'external_manifest_sha256':sha(manifest),'source_channel_set':wanted,'target_label_not_used_for_selection':True,'prior_registration_reference':registration or None,'registration_verified':False,'status':'FROZEN_UNSCORED','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'note':'A timestamp now is not prospective preregistration. Use only a legitimate earlier independent registration.'}
 if lockfile.is_file():
  old=jload(lockfile)
  immutable=['dataset_id','independence_group','source_r09_job','source_checkpoint_sha256','source_normalization_sha256','external_manifest_sha256']
  for key in immutable:
   if old.get(key)!=inputs[key]:raise RuntimeError('EXTERNAL_LOCK_MISMATCH: target or source changed after lock. Cannot silently replace evidence.')
  print('LOCK already exists and matches',lockfile)
 else:write(lockfile,inputs);print('EXTERNAL LOCK CREATED:',lockfile)
 return lockfile,inputs,r09cfg,frame

def score_once(cfg,manifest,device='auto'):
 import torch
 fz,lock_data,rcfg,frame=lock(cfg,manifest)
 path=fz.parent;outfile=path/'SUBJECT_PREDICTIONS_SEALED.csv';result=path/'ONE_SHOT_EVALUATION.json'
 if outfile.exists() or result.exists():
  raise RuntimeError(f'External test already scored; rerunning would constitute reuse: {path}. Refuse by default.')
 ch=list(lock_data['source_channel_set']);save_dir=Path(lock_data['source_checkpoint']).parent
 with np.load(save_dir/'train_only_norm.npz',allow_pickle=False) as z:mu=np.asarray(z['mean'],np.float32);sd=np.asarray(z['std'],np.float32)
 if len(mu)!=len(ch) or not np.isfinite(sd).all() or (sd<=0).any():raise RuntimeError('Checkpoint normalization bad')
 if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
 model=load_repo_model(rcfg,len(ch),2,device)
 state=torch.load(lock_data['source_checkpoint'],map_location='cpu',weights_only=True)
 model.load_state_dict(state['model'],strict=True);model.eval()
 labels={'HC':0,('SZ' if set(frame.diagnosis)=={'HC','SZ'} else 'AD'):1}
 out=[]
 for i,row in frame.iterrows():
  data,sfreq,kind,channel_names=load_signal(row)
  if abs(sfreq-float(row.sfreq))>1e-3:raise RuntimeError('sfreq in EEG header disagrees with manifest: '+str(row.filepath))
  X=signal_windows(data,sfreq,kind,channel_names,ch,target_fs=128)
  if len(X)<int(rcfg['harmonize']['min_windows_per_participant']):raise RuntimeError('Too few windows: '+row.participant_id)
  nmax=int(rcfg['training']['validation_windows_per_participant']);
  if len(X)>nmax:X=X[np.linspace(0,len(X)-1,nmax).round().astype(int)]
  X=np.clip((X-mu[None,:,None])/sd[None,:,None],-float(rcfg['harmonize']['clip_z']),float(rcfg['harmonize']['clip_z'])).astype(np.float32)
  prob=[]
  with torch.no_grad():
   for st in range(0,len(X),128):
    y=model(torch.as_tensor(np.ascontiguousarray(X[st:st+128]),device=device));prob.extend(torch.softmax(y,dim=1)[:,1].cpu().numpy())
  out.append({'dataset_id':str(row.dataset_id),'participant_id':str(row.participant_id),'y_true':labels[str(row.diagnosis)],'p1':float(np.mean(prob)),'n_windows':len(X),'source_r09_job_id':lock_data['source_r09_job']})
  print(f'[EXTERNAL HOLDOUT] {len(out)}/{len(frame)} participants scored',flush=True)
 df=pd.DataFrame(out)
 if df.y_true.nunique()!=2:raise ValueError('Both classes required on external cohort')
 # Finalize atomically only after full cohort was scored.
 met=group_metrics(df)
 from r09_core import ci_bootstrap
 ci={k:ci_bootstrap(df,k,n=2000,seed=9717) for k in ['accuracy','balanced_accuracy','auroc','brier']}
 result_data={'status':'SCORED_ONCE','dataset_id':lock_data['dataset_id'],'source_dataset':lock_data['source_model_dataset'],'source_job':lock_data['source_r09_job'],'n':len(df),'metrics':met,'participant_bootstrap_ci':ci,'label':'EXPLORATORY_NEW_EXTERNAL' if not lock_data.get('prior_registration_reference') else 'REGISTRATION_CLAIM_REQUIRES_INDEPENDENT_VERIFICATION','not_necessarily_preregistered':True,'no_second_run':True}
 df.to_csv(outfile,index=False);write(result,result_data)
 print('NEW EXTERNAL ONE-SHOT SCORED:',result,flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--manifest',default='');ap.add_argument('--action',choices=['readiness','lock','score'],default='readiness');ap.add_argument('--device',default='auto');ap.add_argument('--registration-reference',default='');a=ap.parse_args();cfg=jload(a.config)
 if not a.manifest:
  safe_status(auditdir(cfg),'05_external','BLOCKED_NEW_COHORT_REQUIRED','Provide an independently acquired, correctly labeled SZ/HC and AD/HC cohort, with verified montage and dataset independence. Existing Warsaw/Moscow and ds006036 do not qualify as untouched.')
  return
 if a.action=='readiness':
  frame,family=manifest_load(cfg,a.manifest);_,rcfg,_=pick_manifest_config(cfg);n,ds,ch,folder=source_selection(cfg,frame,family,rcfg)
  print(f'EXTERNAL READY; family={family} subjects={len(frame)} frozen reference candidate job={n} source={ds} channels={len(ch)}; no labels used for choosing model')
 elif a.action=='lock':lock(cfg,a.manifest,a.registration_reference)
 elif a.action=='score':score_once(cfg,a.manifest,a.device)

if __name__=='__main__':main()
