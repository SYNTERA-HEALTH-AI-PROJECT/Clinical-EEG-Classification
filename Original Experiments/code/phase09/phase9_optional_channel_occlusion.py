"""Phase11C optional frozen MTDNet channel-mean-replacement pilot: 3 QC-quantile
TEST windows per subject x 19 indexed channels. No training, no disease-label-based
window selection, no atlas claims; channel mapping must be externally verified.
"""
import argparse, json, sys, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from phase7_matched_controls import npz_bag,sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(fig,out,n):
 fig.tight_layout();fig.savefig(out/(n+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(n+'.svg'),bbox_inches='tight');plt.close(fig)
def main():
 p=argparse.ArgumentParser()
 for n in ['root','repo','strict-dir','qc-manifest','folds','logit-cache','phase9','out']:p.add_argument('--'+n,required=True)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 strict=Path(a.strict_dir);meta=json.loads((strict/'provenance.json').read_text());modelpath=Path(a.repo)/'src'/'model.py'
 for n,path,k in [('official model',modelpath,'official_model_sha256'),('folds',a.folds,'folds_sha256'),('QC',a.qc_manifest,'qc_manifest_sha256')]:
  if sha(path)!=meta[k]:raise ValueError(n+' hash mismatch: refusing to use incorrect checkpoint')
 with zipfile.ZipFile(a.phase9) as z:
  q=pd.read_csv(io.BytesIO(z.read('phase9B/quality_proxy_OOF_windows.csv')))
  qmeta=json.loads(z.read('phase9B/quality_proxy_provenance.json'))
 if qmeta['original_fold_sha256']!=sha(a.folds):raise ValueError('Phase9 OOF fold mismatch')
 q=q[q.qc_status.eq('KEEP_AUDITED')].copy()
 if len(q)!=54754 or q.duplicated(['subject_id','npz_index','start_sample']).any():raise ValueError('Invalid Phase9 retained-window QC scores')
 qm={sid:g.set_index('npz_index') for sid,g in q.groupby('subject_id')}
 qc=pd.read_csv(a.qc_manifest)
 if len(qc)!=60417 or int(qc.retained_qc.sum())!=54754:raise ValueError('QC mask mismatch')
 qc={sid:g for sid,g in qc.groupby('subject_id')}
 cache=Path(a.logit_cache);idx=pd.read_csv(cache/'index.csv');cp=json.loads((cache/'provenance.json').read_text())
 if cp['model_sha']!=sha(modelpath) or cp['qc_sha']!=sha(a.qc_manifest) or cp['folds_sha']!=sha(a.folds):raise ValueError('Logit cache incompatible')
 ix=idx[idx.role.eq('test')]
 if len(ix)!=101 or int(ix.n_windows.sum())!=54754 or ix.duplicated('subject_id').any():raise ValueError('Bad TEST logit cache')
 sys.path.insert(0,str(modelpath.parent));from model import RNN_EEG
 dev='cuda' if torch.cuda.is_available() else 'cpu';records=[]
 for f in range(1,6):
  with np.load(strict/f'fold{f}_train_norm.npz',allow_pickle=False) as d:mu=d['mean'].astype('float32');sd=d['std'].astype('float32')
  if mu.shape!=(19,) or sd.shape!=(19,) or (sd<=0).any():raise ValueError('Invalid train-only normalizer')
  model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(dev)
  ck=torch.load(strict/f'fold{f}_best.pt',map_location=dev,weights_only=True)
  if int(ck['fold'])!=f or ck['official_model_sha256']!=sha(modelpath):raise ValueError('Bad checkpoint for fold')
  model.load_state_dict(ck['state']);model.eval()
  for r in ix[ix.fold.eq(f)].itertuples(index=False):
   x,starts,indices=npz_bag(Path(a.root),r.subject_id,qc)
   with np.load(cache/r.cache_file,allow_pickle=False) as zz:
    p0=zz['prob'];oldidx=zz['index'];oldstarts=zz['starts'];lab=int(zz['label']);oldfold=int(zz['fold'])
   if (len(x)!=len(p0) or lab!=int(r.label) or oldfold!=f or
       not np.array_equal(indices,oldidx) or not np.array_equal(starts,oldstarts)):
    raise ValueError('Frozen test logit/EEG misalignment '+r.subject_id)
   qi=qm[r.subject_id].loc[indices]
   if not np.array_equal(qi.start_sample.to_numpy(int),starts) or not qi.fold.eq(f).all():raise ValueError('QC OOF misalignment '+r.subject_id)
   # Signal selection is frozen and LABEL-BLIND: near 10th, 50th and 90th percentile of retained QC proxy.
   order=np.argsort(qi.audit_keep_proxy_score.to_numpy(float),kind='stable')
   chosen=[int(order[round(frac*(len(order)-1))]) for frac in [0.1,0.5,0.9]]
   if len(set(chosen))!=3:raise ValueError('Duplicate selected windows '+r.subject_id)
   xx=np.clip((x[chosen]-mu[None,:,None])/sd[None,:,None],-12,12).astype('float32')
   with torch.inference_mode():
    base=torch.softmax(model(torch.from_numpy(xx).to(dev)),dim=1)[:,1].cpu().numpy()
   if np.max(np.abs(base-p0[chosen]))>2e-4:raise ValueError('Selected original frozen probabilities not reproduced '+r.subject_id)
   # Independent mean-replacement for each channel, in normalized input units.
   pert=np.repeat(xx,19,axis=0);chs=np.tile(np.arange(19),3);pert[np.arange(len(pert)),chs,:]=0.0
   pp=[]
   with torch.inference_mode():
    for k in range(0,len(pert),128):
     pp.extend(torch.softmax(model(torch.from_numpy(pert[k:k+128]).to(dev)),dim=1)[:,1].cpu().numpy())
   pp=np.asarray(pp).reshape(3,19)
   for t,(name,j) in enumerate(zip(['low','middle','high'],chosen)):
    sign=1 if base[t]>=.5 else -1
    for c in range(19):
     records.append({'subject_id':r.subject_id,'fold':f,'label':lab,'qc_rank':name,'npz_index':int(indices[j]),'start_sample':int(starts[j]),
        'channel_index_0based':c,'heldout_qc_proxy':float(qi.audit_keep_proxy_score.iloc[j]),'baseline_sz_prob':float(base[t]),
        'channel_occluded_sz_prob':float(pp[t,c]),'predicted_class_probability_drop':float(sign*(base[t]-pp[t,c]))})
  print('OCCLUSION fold',f,'complete',flush=True)
  del model
  if torch.cuda.is_available():torch.cuda.empty_cache()
 df=pd.DataFrame(records)
 if len(df)!=101*3*19 or df.groupby(['subject_id','qc_rank']).channel_index_0based.nunique().ne(19).any():raise ValueError('Incomplete occlusion output')
 df.to_csv(out/'phase11_channel_occlusion.csv',index=False)
 subj=df.groupby(['subject_id','channel_index_0based'],as_index=False).predicted_class_probability_drop.mean()
 subj=subj.rename(columns={'predicted_class_probability_drop':'subject_mean_drop'})
 summary=subj.groupby('channel_index_0based').subject_mean_drop.agg(['mean','std','count']).reset_index()
 summary.to_csv(out/'phase11_channel_index_summary.csv',index=False)
 fig,ax=plt.subplots(figsize=(8,4.2));ax.bar(summary.channel_index_0based,summary['mean']);ax.axhline(0,linestyle='--');ax.set(xlabel='Original channel index (0-based; montage not assumed)',ylabel='Mean drop in model-predicted class probability',title='Frozen EEG channel mean-replacement (3 segments per subject)');plot(fig,out,'P11_F07_channel_index_occlusion')
 fig,ax=plt.subplots(figsize=(7,4.1))
 data=[df[df.qc_rank==s].groupby('subject_id').predicted_class_probability_drop.apply(lambda z:abs(z).mean()).to_numpy() for s in ['low','middle','high']]
 ax.boxplot(data,tick_labels=['Low QC proxy','Mid QC proxy','High QC proxy'],showfliers=False);ax.set(ylabel='Mean absolute channel-replacement effect',title='Input sensitivity by held-out QC rank');plot(fig,out,'P11_F08_channel_effect_by_qc')
 (out/'provenance.json').write_text(json.dumps({'n_people':101,'selected_segments':303,'forward_perturbations':5757,'channel_index_only':True,'replacement':'standardized channel = 0 (train-channel mean)','selection':'pre-fixed retained QC OOF percentile 10/50/90, label-blind','same_five_test_folds':True,'no_training':True,'claim_limit':'Model input sensitivity on selected segments, not subject-level XAI or causal biomarker','model_sha':sha(modelpath),'folds_sha':sha(a.folds),'qc_sha':sha(a.qc_manifest)},indent=2))
 print('PASS optional input pilot: 101 subjects, 303 windows, 5,757 channel perturbations; NO TRAINING')
if __name__=='__main__':main()
