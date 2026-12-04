#!/usr/bin/env python3
"""Read-only R04 EEGNet source and checkpoint discovery. Does not create models."""
import argparse, ast, csv, io, json, os, re, hashlib
from pathlib import Path

BAD_DIRS={'clinical_eeg_revision_results','external_r09_inputs','data','crops','cache','caches','windows','checkpoints','02_runs','runs','figures','venv','.git','__pycache__','node_modules','site-packages','raw','results','r04_adftd_prepared_cache','r05_adftd_robustness','r07_xai_reliability'}
SOURCE_PATTERN=re.compile(r'(?i)(class\s+(?:\w*eegnet\w*)|def\s+(?:\w*eegnet\w*|make_eegnet)\s*\(|EEGNetCanonical)')

def jsonout(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')

def scan(root,max_files=12000):
 matches=[];seen=0
 for base,dirs,files in os.walk(root):
  dirs[:]=[d for d in dirs if d.lower() not in BAD_DIRS and not d.startswith('.')]
  for filename in files:
   if not filename.endswith(('.py','.ipynb')):continue
   seen+=1
   if seen>max_files:return matches,seen,True
   p=Path(base)/filename
   try:
    if p.stat().st_size>3_000_000:continue
    src=p.read_text(encoding='utf8',errors='replace')
    if filename.endswith('.ipynb'):
     nb=json.loads(src);src='\n'.join(''.join(c.get('source',[])) for c in nb.get('cells',[]) if c.get('cell_type')=='code')
    match=SOURCE_PATTERN.search(src)
    if match:
     line=src[:match.start()].count('\n')+1
     matches.append({'path':str(p),'line':line,'matched_text':match.group(0),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
   except (OSError,ValueError,UnicodeError) as exc:
    print('[WARN] Cannot inspect:',p,exc,flush=True)
 return matches,seen,False

def find_checkpoint(r04root,task):
 root=Path(r04root)
 pref=[root/task/'05_EEGNET'/'runs'/'rep01_fold1_seed2026'/'best.pt',root/'05_EEGNET'/'runs'/'rep01_fold1_seed2026'/'best.pt']
 for p in pref:
  if p.is_file():return p
 for p in [root/task,root]:
  if p.is_dir():
   found=list(p.glob('**/05_EEGNET/runs/rep01_fold1_seed2026/best.pt'))
   if found:return found[0]
 return None

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-root',required=True);ap.add_argument('--output-root',required=True)
 ap.add_argument('--r04-base',help='Existing R04_BASELINES_CONFOUNDS_RESUME folder; default under ASEEG')
 ap.add_argument('--max-code-files',type=int,default=12000)
 a=ap.parse_args()
 src=Path(a.source_root);out=Path(a.output_root)/'04_M9_CLOSEOUT';out.mkdir(parents=True,exist_ok=True)
 r04=Path(a.r04_base or src/'Revision/CLINICAL_EEG_REVISION_RESULTS/R04_BASELINES_CONFOUNDS_RESUME')
 candidates,seen,truncated=scan(src,a.max_code_files)
 for r in candidates:print('FOUND EEGNET CODE',r['path'],'line',r['line'],r['matched_text'],flush=True)
 import pandas as pd
 pd.DataFrame(candidates,columns=['path','line','matched_text','sha256']).to_csv(out/'EEGNET_SOURCE_CANDIDATES.csv',index=False)
 check=[]
 for t in ('ASEEG_EC','ASEEG_EO','ADFTD_BINARY','ADFTD_THREECLASS'):
  ck=find_checkpoint(r04,t)
  record={'task':t,'checkpoint_path':str(ck) if ck else None,'available':bool(ck),'sha256':None,'parameters_from_checkpoint':None,'parameter_tensors':None,'first_keys':None}
  if ck:
   import torch
   obj=torch.load(ck,map_location='cpu',weights_only=True)
   state=obj['model'] if isinstance(obj,dict) and isinstance(obj.get('model'),dict) else obj.get('state',obj) if isinstance(obj,dict) else obj
   if isinstance(state,dict):
    record.update(sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),parameters_from_checkpoint=int(sum(v.numel() for k,v in state.items() if hasattr(v,'numel') and not any(s in k for s in ('running_mean','running_var','num_batches_tracked')))),parameter_tensors=len(state),first_keys={k:list(v.shape) for k,v in list(state.items())[:8] if hasattr(v,'shape')})
   print('CHECKPOINT',t,ck,'parameter_count_rough',record['parameters_from_checkpoint'],flush=True)
  else:print('CHECKPOINT MISSING',t,'under',r04,flush=True)
  check.append(record)
 jsonout(out/'R04_EEGNET_DISCOVERY.json',{'source_root':str(src),'r04_base':str(r04),'files_scanned':seen,'truncated':truncated,'code_candidates':candidates,'checkpoints':check,'warning':'Source matching or tensor-shape matching alone is NOT verification of exact architecture; use original R04 training source with strict checkpoint load.'})
 print('\nTO CONTINUE: use 02_profile_eegnet.py with --model-py <exact R04 .py> --factory <class-or-function> --kwargs-json <constructor arguments>. The program checks strict state_dict loading. No retraining needed.',flush=True)

if __name__=='__main__':main()
