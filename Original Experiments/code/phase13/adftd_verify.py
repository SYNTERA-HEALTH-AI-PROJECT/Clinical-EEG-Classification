"""Independent reconstructed author-compatible ADFTD folder integrity and leakage audit."""
import argparse, json, sys
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
from adftd_common import subjects_table,split_audit,BIN_LABEL,TRI_LABEL,CANONICAL

def verify(raw,out,full_signal_check=False,binary_only=False):
 root=Path(raw);out=Path(out)
 df=subjects_table(root); split_binary=split_audit(df);split_tri=split_audit(df,True)
 checks={}
 tasks=[('hc-ad',split_binary,BIN_LABEL,65)]
 if not binary_only:tasks.append(('hc-ftd-ad',split_tri,TRI_LABEL,88))
 for task,split,labels,cnt in tasks:
  ann=out/f'annot_all_{task}.csv'
  if not ann.exists():raise FileNotFoundError(ann)
  d=pd.read_csv(ann)
  if list(d.columns)!=['crop_file','label','original_rec']:raise ValueError(f'{ann} wrong CSV columns {d.columns.tolist()}')
  if len(d)==0 or d.crop_file.duplicated().any():raise ValueError(f'{ann} empty or duplicate crop_file')
  actual={s:int(z) for s,z in d.groupby('original_rec').label.first().items()}
  expected={s['subject_id']:s['label'] for s in split}
  if actual!=expected:raise ValueError(f'{task}: label/subject assignment mismatch')
  if d.groupby('original_rec').label.nunique().max()!=1:raise ValueError(f'{task} mixed labels for subject')
  if d.original_rec.nunique()!=cnt:raise ValueError(f'{task} wrong subject count')
  files=[out/'data'/name for name in d.crop_file]
  missing=[str(p) for p in files if not p.is_file()]
  if missing:raise FileNotFoundError(f'{task} missing {len(missing)} crops: {missing[:3]}')
  samples=files if full_signal_check else files[::max(1,len(files)//200)]
  for p in samples:
   x=np.load(p,allow_pickle=False,mmap_mode='r')
   if x.shape!=(19,500) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError(f'Bad NPY crop: {p}: {x.shape}, {x.dtype}')
  roles={z['subject_id']:z['split'] for z in split}
  counts=Counter(roles[s] for s in actual)
  checks[task]={'n_subjects':cnt,'n_crops':len(d),'n_train_subjects':counts['train'],
                'n_val_subjects':counts['val'],'n_test_subjects':counts['test'],
                'n_checked_signal_files':len(samples),'n_missing_crops':0,'label_mapping':labels}
 info={'status':'PASS_AUTHOR_COMPATIBLE_INDEPENDENT_RECONSTRUCTION','output':str(out),'tasks':checks,
       'not_exact_author_dataset':True,'all_subject_splits_disjoint':True}
 (out/'phase15_integrity.json').write_text(json.dumps(info,indent=2),encoding='utf8')
 return info
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--data',required=True);p.add_argument('--full-signal-check',action='store_true');p.add_argument('--binary-only',action='store_true');a=p.parse_args()
 result=verify(a.raw,a.data,a.full_signal_check,a.binary_only);print(json.dumps(result,indent=2))
