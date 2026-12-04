"""M6 P3 leave-one-dataset-out pooled-training. No 2-cohort pseudopooling.
 Requires >=3 VERIFIED and DISTINCT development cohorts in same disease family;
 never trains on a cohort reserved for a new untouched evaluation.
"""
from __future__ import annotations
import argparse,traceback
from pathlib import Path
import pandas as pd
from common import *
from r09_core import (read_registry,read_manifest,parse_channels,channel_set,check_independence,log)
from r09_reference import training_job,model_device

def get_config(cfg,external_cfg):
 _,base,_=pick_manifest_config(cfg)
 if external_cfg:
  addon=jload(external_cfg)
  for k in ('registry_csv','raw_manifest_csv'):
   if not addon.get(k) or not Path(addon[k]).is_file():raise RuntimeError(f'Extended registry/manifest must be verified: {k}')
  base.update({k:addon[k] for k in ('registry_csv','raw_manifest_csv')})
  base['cache_input_roots']=list(dict.fromkeys([str(resolve_r09(cfg)/'00_HARMONIZED')]+addon.get('cache_input_roots',[])))
 # Never write into R09 source.
 base['output_root']=str(outdir(cfg)/'06_POOLED_LODO')
 return base

def build(cfg,rcfg):
 registry=read_registry(rcfg)
 manifest=read_manifest(rcfg)
 available=manifest.drop_duplicates(['dataset_id','participant_id']).groupby('dataset_id').participant_id.nunique().to_dict()
 if 'dataset_role' not in registry:registry['dataset_role']='development'
 # By design, 'untouched_holdout' can never be included in P3.
 registry=registry.loc[~registry.dataset_role.astype(str).isin(['untouched_holdout','external_holdout'])]
 items=[];reasons=[];jobid=1
 for fam,r in registry.groupby('disease_family'):
  ids=list(r.dataset_id)
  groups=r.set_index('dataset_id').independence_group.to_dict()
  if len(set(groups.values()))<3:
   reasons.append(f'{fam}: fewer than THREE independent verified development cohorts; P3 cannot be distinguished from P2')
   continue
  for target in ids:
   # Keep exactly one development cohort from each independent original source group.
   seen=set();others=[]
   for candidate in ids:
    group=groups[candidate]
    if candidate!=target and group!=groups[target] and group not in seen:
     others.append(candidate);seen.add(group)
   # More stringent than mere >= 3 datasets: two OTHER separate training sources.
   if len(others)<2 or len({groups[x] for x in others})<2:
    reasons.append(f'{fam}/{target}: fewer than two independent source cohorts')
    continue
   try:
    if any(x in ('ASEEG_EC','ASEEG_EO') for x in others+[target]) and not cfg.get('aseeg_montage_independently_verified',False):
     raise RuntimeError('ASEEG Ch01..Ch19 electrode montage is unverified; no cross-cohort mapping')
    if 'MOSCOW_SZ' in others+[target] and not cfg.get('moscow_montage_independently_verified',False):
     raise RuntimeError('Moscow electrode order has no independently validated source map in current records')
    for ds in others:check_independence(rcfg,ds,target)
    ch=channel_set(rcfg,fam,others+[target])
   except Exception as e:
    reasons.append(f'{fam}/{target}: {e}')
    continue
   for seed in [2026,2027,2028]:
    items.append({'job_id':jobid,'stage':'P3_POOLED_LODO','family':fam,'sources':';'.join(sorted(others)),'target':target,'repeat':1,'fold':1,'seed':seed,'channels':','.join(ch),'note':'leave one dataset out; pooled two or more independent development sources'})
    jobid+=1
 df=pd.DataFrame(items,columns=['job_id','stage','family','sources','target','repeat','fold','seed','channels','note'])
 return df,reasons

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--extended-r09-config',default='');ap.add_argument('--action',choices=['readiness','run'],default='readiness');ap.add_argument('--device',default='auto');ap.add_argument('--start',type=int,default=1);ap.add_argument('--end',type=int,default=100000);a=ap.parse_args();cfg=jload(a.config);base=get_config(cfg,a.extended_r09_config)
 df,reasons=build(cfg,base);out=outdir(cfg)/'06_POOLED_LODO';out.mkdir(parents=True,exist_ok=True)
 if not df.empty:df.to_csv(out/'P3_ASSIGNMENTS.csv',index=False)
 write(out/'P3_READINESS.json',{'eligible_jobs':len(df),'blocked_reasons':reasons,'note':'P3 requires 3 independent development cohorts with matching verified electrode maps and source caches; untouched holdout must remain excluded'})
 if df.empty:
  safe_status(auditdir(cfg),'06_pooled_lodo','BLOCKED_MORE_COHORTS_REQUIRED','; '.join(reasons) or 'No eligible same-disease three-cohort designs')
  return
 if a.action=='readiness':
  safe_status(auditdir(cfg),'06_pooled_lodo','READY_NOT_RUN',f'{len(df)} P3 jobs; eligible sources/targets in {out}/P3_ASSIGNMENTS.csv')
  return
 total=0;errors=0
 for _,row in df[(df.job_id>=a.start)&(df.job_id<=a.end)].iterrows():
  folder=out/'02_RUNS'/f'job{int(row.job_id):05d}';folder.mkdir(parents=True,exist_ok=True)
  done=folder/'run_metrics.json'
  if done.is_file() and jload(done).get('status')=='COMPLETE':
   print('[P3] ALREADY COMPLETE',row.job_id);continue
  try:
   log(folder,f'P3 job {row.job_id} start, heldout cohort {row.target}',status='RUNNING')
   training_job(base,row.to_dict(),folder,model_device(base,a.device));total+=1
  except Exception as e:
   errors+=1;write(folder/'ERROR.json',{'error':repr(e),'traceback':traceback.format_exc()});print('[P3] ERROR',row.job_id,repr(e),flush=True)
 safe_status(auditdir(cfg),'06_pooled_lodo','COMPLETE' if not errors else 'PARTIAL',f'P3 new jobs {total}, failed {errors}')

if __name__=='__main__':main()
