"""Optional reviewer 7.2: validation-controlled model width and 4/8-channel ablations.
 Same R09 P1 participants/folds/seeds; no need for raw 500-Hz files. Structural limitations
 remain: 1-s, 128-Hz windows only; cannot claim true window/sampling-rate sensitivity.
"""
from __future__ import annotations
import argparse,hashlib,traceback,json
from pathlib import Path
import numpy as np
import pandas as pd
from common import *
from r09_core import load_bag,write_json,log,parse_channels
from r09_reference import training_job,model_device,assemble

VARIANTS=['montage8','montage4','conv32','lstm8']
NAMED8=['F3','F4','C3','C4','P3','P4','O1','O2']
NAMED4=['F3','C4','P3','O2']

def choice(original,variant):
 if not variant.startswith('montage'):return list(original)
 k=8 if variant=='montage8' else 4
 if len(original)<k:raise ValueError(f'Cannot select {k} channels from {len(original)}')
 if original[0].startswith('Ch'):
  # Anonymous ASEEG: no anatomical claim. Deterministic indices from original 19.
  ids=np.linspace(0,len(original)-1,k).round().astype(int)
  return [original[int(i)] for i in ids]
 names=NAMED8 if k==8 else NAMED4
 if not set(names).issubset(original):
  raise RuntimeError(f'Named montage required {names} missing {set(names)-set(original)}')
 return names

def make_cache(cfg,rcfg,ds,sid,original,reduced,ab_root):
 key='C'+str(len(reduced))+'_'+hashlib.sha256(','.join(reduced).encode()).hexdigest()[:10]
 f=ab_root/'00_HARMONIZED'/ds/key/'subjects'/(sid+'.npz')
 if f.is_file() and f.with_suffix('.done.json').is_file():return
 X=load_bag(rcfg,ds,sid,original)
 index=[original.index(x) for x in reduced]
 sub=np.ascontiguousarray(X[:,index,:])
 f.parent.mkdir(parents=True,exist_ok=True)
 tmp=f.with_name(f.name+'.tmp.npz');np.savez_compressed(tmp,X=sub,channels=np.asarray(reduced,dtype=str));tmp.replace(f)
 write(f.with_suffix('.done.json'),{'status':'COMPLETE','source_dataset':ds,'source_participant_id':sid,'channel_labels':reduced,'note':'channel-subset selection from existing harmonized bag; never raw 500 Hz'})

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--variants',default='montage8,montage4,conv32,lstm8');ap.add_argument('--datasets',default='ALL');ap.add_argument('--repeats',type=int,default=1);ap.add_argument('--start',type=int,default=1);ap.add_argument('--end',type=int,default=100000);ap.add_argument('--max-jobs',type=int,default=0);ap.add_argument('--device',default='auto');ap.add_argument('--dry-run',action='store_true');a=ap.parse_args();cfg=jload(a.config)
 _,rcfg,_=pick_manifest_config(cfg);jobs,_=read_jobs(cfg)
 kinds=[x.strip() for x in a.variants.split(',') if x.strip()]
 if not set(kinds).issubset(VARIANTS):raise ValueError('Unknown variants '+str(set(kinds)-set(VARIANTS)))
 eligible=jobs[(jobs.stage=='P1_WITHIN')&(jobs.repeat.astype(int)<=a.repeats)&(jobs.job_id>=a.start)&(jobs.job_id<=a.end)]
 if a.datasets!='ALL':eligible=eligible[eligible.target.isin([z.strip() for z in a.datasets.split(',')])]
 wanted=[(row,variant) for _,row in eligible.iterrows() for variant in kinds]
 if a.max_jobs>0:wanted=wanted[:a.max_jobs]
 if a.dry_run:
  print('Ablation jobs:',len(wanted),'variants:',kinds,'repeats:',a.repeats)
  return
 out=outdir(cfg)/'08_ABLATIONS';success=skip=errors=0
 for row,variant in wanted:
  jid=int(row.job_id);f=out/'02_RUNS'/variant/f'job{jid:05d}'
  if (f/'run_metrics.json').is_file() and jload(f/'run_metrics.json').get('status')=='COMPLETE':
   skip+=1;continue
  try:
   f.mkdir(parents=True,exist_ok=True)
   ch0=parse_channels(row.channels);ch=choice(ch0,variant)
   # Exact original heldout ID check, before any training.
   original_pred=resolve_r09(cfg)/'02_RUNS/P1_WITHIN'/f'job{jid:05d}'/'test_predictions.csv'
   if not original_pred.is_file():raise FileNotFoundError('Missing R09 reference predictions: '+str(original_pred))
   check_ch,tr,va,te,meta,prov=assemble(rcfg,row.to_dict())
   ref=pd.read_csv(original_pred,dtype={'participant_id':str})
   expected=set(zip(ref.dataset_id.astype(str),ref.participant_id.astype(str)))
   if set((str(ds),str(sid)) for ds,sid in te)!=expected:raise RuntimeError(f'Test split mismatch against R09 job {jid}')
   trial=dict(rcfg);trial['training']=dict(rcfg['training']);trial['output_root']=str(out)
   trial['cache_input_roots']=list(dict.fromkeys([str(out/'00_HARMONIZED'),str(resolve_r09(cfg)/'00_HARMONIZED')]+list(rcfg.get('cache_input_roots',[]))))
   if variant=='conv32':trial['training']['first_layer_ch']=32
   if variant=='lstm8':trial['training']['lstm_nch']=8
   if variant.startswith('montage'):
    all_ids=list(dict.fromkeys(tr+va+te))
    for ds,sid in all_ids:make_cache(cfg,rcfg,ds,sid,ch0,ch,out)
   changed=row.to_dict();changed['channels']=','.join(ch)
   log(f,f'Starting {variant} R09 job {jid}, split unchanged',status='RUNNING')
   training_job(trial,changed,f,model_device(trial,a.device))
   write(f/'ABLATED_CONFIG.json',{'variant':variant,'r09_reference_job_id':jid,'source_channels':ch0,'run_channels':ch,'original_study_test_ids_verified':True,'training_config_delta':{'first_layer_ch':trial['training']['first_layer_ch'],'lstm_nch':trial['training']['lstm_nch']},'limit':'1s/128Hz harmonized R09 inputs; not a raw sampling-rate or electrode physiology test'})
   success+=1
  except Exception as e:
   errors+=1;f.mkdir(parents=True,exist_ok=True)
   write(f/'ERROR.json',{'job':jid,'variant':variant,'error':repr(e),'traceback':traceback.format_exc()})
   print('[R11 ABLATION ERROR]',variant,jid,repr(e),flush=True)
  if (success+skip+errors)%5==0:print('[R11 ABLATION PROGRESS]',{'complete':success,'skipped':skip,'errors':errors,'total':len(wanted)},flush=True)
 safe_status(auditdir(cfg),'08_ablations','COMPLETE' if not errors else 'PARTIAL',f'{len(wanted)} requested; newly complete {success}; resumed/skipped {skip}; errors {errors}; raw/window/bandpass not addressed')

if __name__=='__main__':main()
