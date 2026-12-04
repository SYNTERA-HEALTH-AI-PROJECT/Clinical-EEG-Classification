"""One-pass (or resume) frozen Phase4B inference on VAL/TEST only; no training.
Only trusted original strict-QC mask/checkpoints and original folds may be used.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from phase7_matched_controls import sha, npz_bag


def main():
 p=argparse.ArgumentParser()
 for n in ['root','folds','repo','strict-dir','qc-manifest','out']:p.add_argument('--'+n,required=True)
 p.add_argument('--batch',type=int,default=256);p.add_argument('--phase8-cache',default='');a=p.parse_args()
 root=Path(a.root);strict=Path(a.strict_dir);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 modelpath=Path(a.repo)/'src'/'model.py'
 meta=json.loads((strict/'provenance.json').read_text())
 for kind,path,k in [('model',modelpath,'official_model_sha256'),('folds',a.folds,'folds_sha256'),('QC',a.qc_manifest,'qc_manifest_sha256')]:
  if sha(path)!=meta[k]:raise ValueError(f'{kind} source hash mismatch')
 qc=pd.read_csv(a.qc_manifest)
 if (len(qc)!=60417 or qc.duplicated(['subject_id','npz_index']).any() or int(qc.retained_qc.sum())!=54754 or
     (qc.qc_status.eq('KEEP_AUDITED')!=qc.retained_qc.astype(bool)).any()):raise ValueError('Original frozen QC manifest mismatch')
 q={k:v for k,v in qc.groupby('subject_id')}
 fold=pd.read_csv(a.folds)
 if len(fold)!=505 or fold.duplicated(['outer_fold','subject_id']).any() or set(fold.outer_fold)!=set(range(1,6)):
  raise ValueError('Fixed fold file invalid')
 orig=pd.read_csv(strict/'OOF_subject_predictions.csv').set_index('subject_id')
 if len(orig)!=101 or orig.index.has_duplicates:raise ValueError('Original Phase4B OOF missing')
 sys.path.insert(0,str(modelpath.parent));from model import RNN_EEG
 device='cuda' if torch.cuda.is_available() else 'cpu'
 rows=[]
 for f in range(1,6):
  ff=fold[(fold.outer_fold==f)&fold.role.isin(['val','test'])]
  with np.load(strict/f'fold{f}_train_norm.npz',allow_pickle=False) as n:
   mu=n['mean'].astype('float32');sd=n['std'].astype('float32')
  if mu.shape!=(19,) or sd.shape!=(19,) or (sd<=0).any():raise ValueError('Bad normalization')
  model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
  ck=torch.load(strict/f'fold{f}_best.pt',map_location=device,weights_only=True)
  if ck['official_model_sha256']!=sha(modelpath) or int(ck['fold'])!=f:raise ValueError('Checkpoint provenance mismatch')
  model.load_state_dict(ck['state']);model.eval()
  for t in ff.itertuples(index=False):
   sid=t.subject_id;role=t.role
   dest=out/f'fold{f}'/f'{sid}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
   x,starts,ix=npz_bag(root,sid,q)
   expected=int(q[sid].retained_qc.sum())
   if len(x)!=expected:raise ValueError('Retained count mismatch '+sid)
   if dest.exists():
    with np.load(dest,allow_pickle=False) as zz:
     prob=zz['prob'];cached_ix=zz['index'];cached_starts=zz['starts'];cached_label=int(zz['label']);cached_fold=int(zz['fold'])
    if (cached_label!=int(sid.startswith('sz')) or cached_fold!=f or len(prob)!=len(x) or
        not np.array_equal(cached_ix,ix) or not np.array_equal(cached_starts,starts) or not np.isfinite(prob).all()):
     raise ValueError('Existing cache corrupted '+str(dest))
   else:
    phase8=Path(a.phase8_cache)/f'fold{f}'/f'{sid}.npz' if a.phase8_cache else None
    if phase8 and phase8.is_file():
     cachemeta=json.loads((Path(a.phase8_cache)/'provenance.json').read_text())
     if cachemeta['model_sha']!=sha(modelpath) or cachemeta['qc_sha']!=sha(a.qc_manifest) or cachemeta['fold_sha']!=sha(a.folds):
      raise ValueError('Phase8 cached features provenance mismatch')
     with np.load(phase8,allow_pickle=False) as old:
      ll=old['L'];oldix=old['index'];oldstarts=old['starts'];oldfold=int(old['fold']);oldlabel=int(old['label'])
     if oldfold!=f or oldlabel!=int(sid.startswith('sz')) or not np.array_equal(oldix,ix) or not np.array_equal(oldstarts,starts) or ll.shape!=(len(x),2):
      raise ValueError('Phase8 cached windows/logits mismatch')
     prob=torch.softmax(torch.from_numpy(ll.astype('float32')),dim=1)[:,1].numpy()
     np.savez_compressed(dest,prob=prob,index=ix,starts=starts,fold=np.int16(f),label=np.int8(sid.startswith('sz')))
     print('REUSED PHASE8',f,sid,flush=True)
    else:
     ps=[]
     with torch.inference_mode():
      for j in range(0,len(x),a.batch):
       xx=np.clip((x[j:j+a.batch]-mu[None,:,None])/sd[None,:,None],-12,12).astype('float32')
       logit=model(torch.from_numpy(xx).to(device))
       ps.append(torch.softmax(logit,dim=1)[:,1].cpu().numpy())
     prob=np.concatenate(ps).astype('float32')
     np.savez_compressed(dest,prob=prob,index=ix,starts=starts,fold=np.int16(f),label=np.int8(sid.startswith('sz')))
   if role=='test':
    o=orig.loc[sid]
    if len(prob)!=int(o.n_windows) or abs(float(prob.mean())-float(o.mean_probability))>2e-5:
     raise ValueError('Phase4B OOF reconstruction failed for '+sid)
   rows.append(dict(fold=f,role=role,subject_id=sid,label=int(sid.startswith('sz')),n_windows=len(prob),cache_file=str(dest.relative_to(out))))
  print('CACHED fold',f,'val/test people',len(ff),flush=True)
  del model
  if torch.cuda.is_available():torch.cuda.empty_cache()
 idx=pd.DataFrame(rows).sort_values(['fold','role','subject_id'])
 if len(idx)!=sum(fold.role.isin(['val','test'])) or len(idx[idx.role=='test'])!=101 or idx[idx.role=='test'].n_windows.sum()!=54754:
  raise ValueError('Cache coverage incomplete')
 idx.to_csv(out/'index.csv',index=False)
 (out/'provenance.json').write_text(json.dumps(dict(source='Phase4B frozen strict-QC VAL+TEST only',model_sha=sha(modelpath),folds_sha=sha(a.folds),qc_sha=sha(a.qc_manifest),subjects_test=101,test_windows=54754,no_training=True),indent=2))
 print('VERIFIED LOGIT CACHE:',out,'subjects',len(idx),'test windows',idx[idx.role=='test'].n_windows.sum())
if __name__=='__main__':main()
