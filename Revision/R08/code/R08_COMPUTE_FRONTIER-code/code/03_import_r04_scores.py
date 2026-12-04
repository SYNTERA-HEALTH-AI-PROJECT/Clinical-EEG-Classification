import argparse,io
from pathlib import Path
import pandas as pd
from r08_common import *

def find_root(cfg,task):
 out=[]
 if task in cfg.get('r04_task_roots',{}):out.append(cfg['r04_task_roots'][task])
 out.extend([str(Path(x)/task) for x in cfg['r04_base_candidates']])
 for z in out:
  p=Path(z)
  if (p/'06_FINAL/all_baseline_summary.csv').is_file():return p
 return None

def read_summary(path):
 df=pd.read_csv(path,header=[0,1],index_col=0)
 if ('balanced_accuracy','mean') not in df.columns:raise ValueError(f'Bad summary schema: {path}')
 return df

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--strict',action='store_true');a=ap.parse_args()
 cfg=read_cfg(a.config);out=Path(cfg['output_root'])/'02_SCORES';out.mkdir(parents=True,exist_ok=True)
 rows=[];missing=[]
 for task in TASKS:
  root=find_root(cfg,task)
  if root is None:
   missing.append(task);print('MISSING R04',task,flush=True);continue
  for fn in ['all_baseline_summary.csv','MTDNet_reference_summary.csv']:
   p=root/'06_FINAL'/fn
   if not p.is_file():missing.append(task+'/'+fn);continue
   d=read_summary(p)
   for m,row in d.iterrows():
    rec={'task':task,'baseline':str(m),'model_group':'MTDNet' if 'MTDNet' in str(m) else ('EEGNet' if 'EEGNet' in str(m) else 'classical_or_metadata'),
         'source_csv':str(p),'performance_unit':'participant-level outer-CV folds'}
    for metric in ['accuracy','balanced_accuracy','macro_f1','auroc','brier','ece','log_loss']:
     for k in ['mean','std']:
      rec[metric+'_'+k]=float(row[(metric,k)]) if (metric,k) in d.columns and pd.notna(row[(metric,k)]) else np.nan
    rows.append(rec)
   print('LOADED',task,fn,'rows',len(d),flush=True)
 if a.strict and missing:raise FileNotFoundError(missing)
 d=pd.DataFrame(rows)
 if not d.empty:d.to_csv(out/'R04_SCORES.csv',index=False)
 atomic_json(out/'STATUS.json',{'status':'COMPLETE' if not missing else 'PARTIAL','missing':missing,'tasks_present':sorted(d.task.unique().tolist()) if len(d) else [],'rows':len(d)})
 print('SCORES',len(d),'MISSING',missing)
if __name__=='__main__':
 import numpy as np
 main()
