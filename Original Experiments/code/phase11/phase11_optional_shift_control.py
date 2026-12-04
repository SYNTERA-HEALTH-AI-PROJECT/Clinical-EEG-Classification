"""No-training complementary channel sensitivity check on the EXACT Phase11C 303
preselected retained TEST windows. One-channel 64-sample circular shift in a
128-sample (1-sec) window; compares with recorded mean-replacement results.
This is a perturbation robustness pilot, not SHAP nor independent validation.
"""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from phase7_matched_controls import npz_bag, sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(fig,out,n):
    fig.tight_layout();fig.savefig(out/(n+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(n+'.svg'),bbox_inches='tight');plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    for n in ['root','repo','strict-dir','qc-manifest','folds','logit-cache','phase11','out']:
        p.add_argument('--'+n,required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    strict=Path(a.strict_dir);modelpath=Path(a.repo)/'src'/'model.py';meta=json.loads((strict/'provenance.json').read_text())
    for name,path,key in [('official model',modelpath,'official_model_sha256'),('original fold',a.folds,'folds_sha256'),('QC manifest',a.qc_manifest,'qc_manifest_sha256')]:
        if sha(path)!=meta[key]:raise ValueError(name+' hash does not match Phase4B frozen evidence')
    with zipfile.ZipFile(a.phase11) as z:
        if z.testzip() is not None:raise ValueError('Corrupt Phase11 archive')
        old=pd.read_csv(io.BytesIO(z.read('phase11C_channel_pilot/phase11_channel_occlusion.csv')))
        previous=json.loads(z.read('phase11C_channel_pilot/provenance.json'))
    if any(previous[k]!=sha(path) for k,path in [('model_sha',modelpath),('folds_sha',a.folds),('qc_sha',a.qc_manifest)]):
        raise ValueError('Phase11C experiment source does not match current raw inputs')
    if len(old)!=5757 or old.duplicated(['subject_id','qc_rank','channel_index_0based']).any():raise ValueError('Prior real-input pilot not complete')
    if old.groupby(['subject_id','qc_rank']).size().ne(19).any():raise ValueError('Missing previous channels')
    selected=old.drop_duplicates(['subject_id','qc_rank']).copy()
    if len(selected)!=303 or selected.subject_id.nunique()!=101 or sorted(selected.qc_rank.unique().tolist())!=['high','low','middle']:
        raise ValueError('Prior fixed selected windows not complete')
    qc=pd.read_csv(a.qc_manifest)
    if len(qc)!=60417 or int(qc.retained_qc.sum())!=54754:raise ValueError('Incorrect frozen QC manifest')
    qc={sid:g for sid,g in qc.groupby('subject_id')}
    cache=Path(a.logit_cache);idx=pd.read_csv(cache/'index.csv');cp=json.loads((cache/'provenance.json').read_text())
    if cp['model_sha']!=sha(modelpath) or cp['folds_sha']!=sha(a.folds) or cp['qc_sha']!=sha(a.qc_manifest):raise ValueError('Prior frozen logits not matched')
    ix=idx[idx.role.eq('test')]
    if len(ix)!=101 or ix.duplicated('subject_id').any() or int(ix.n_windows.sum())!=54754:raise ValueError('Missing held-out cache')
    if set(ix.subject_id)!=set(selected.subject_id):raise ValueError('Participant index mismatch')
    sys.path.insert(0,str(modelpath.parent));from model import RNN_EEG
    dev='cuda' if torch.cuda.is_available() else 'cpu';records=[]
    for fold in range(1,6):
        with np.load(strict/f'fold{fold}_train_norm.npz',allow_pickle=False) as zz:
            mu=zz['mean'].astype('float32');sd=zz['std'].astype('float32')
        if mu.shape!=(19,) or sd.shape!=(19,) or (sd<=0).any():raise ValueError('Invalid original train-only statistics')
        model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(dev)
        ck=torch.load(strict/f'fold{fold}_best.pt',map_location=dev,weights_only=True)
        if int(ck['fold'])!=fold or ck['official_model_sha256']!=sha(modelpath):raise ValueError('Checkpoint/architecture mismatch')
        model.load_state_dict(ck['state']);model.eval()
        for row in ix[ix.fold.eq(fold)].itertuples(index=False):
            sid=row.subject_id;sel=selected[selected.subject_id.eq(sid)].set_index('qc_rank')
            if len(sel)!=3 or not sel.fold.eq(fold).all():raise ValueError('Selection mismatch '+sid)
            x,starts,indices=npz_bag(Path(a.root),sid,qc)
            with np.load(cache/row.cache_file,allow_pickle=False) as zz:
                p0=zz['prob'];storedindex=zz['index'];storedstarts=zz['starts'];lab=int(zz['label']);sf=int(zz['fold'])
            if sf!=fold or lab!=int(row.label) or not np.array_equal(indices,storedindex) or not np.array_equal(starts,storedstarts) or len(p0)!=len(x):raise ValueError('Original EEG/cache mismatch '+sid)
            positions=[]
            for rank in ['low','middle','high']:
                r=sel.loc[rank]
                find=np.flatnonzero((indices==int(r.npz_index))&(starts==int(r.start_sample)))
                if len(find)!=1:raise ValueError('Cannot map prior tested segment '+sid+' '+rank)
                positions.append(int(find[0]))
            xx=np.clip((x[positions]-mu[None,:,None])/sd[None,:,None],-12,12).astype('float32')
            if xx.shape!=(3,19,128):raise ValueError('Unexpected channel/time axes')
            with torch.inference_mode():
                base=torch.softmax(model(torch.from_numpy(xx).to(dev)),dim=1)[:,1].cpu().numpy()
            for j,rank in enumerate(['low','middle','high']):
                r=sel.loc[rank]
                if abs(float(base[j])-float(p0[positions[j]]))>2e-4 or abs(float(base[j])-float(r.baseline_sz_prob))>2e-4:
                    raise ValueError('Prior original model predictions not reproduced '+sid+' '+rank)
            pert=np.repeat(xx,19,axis=0);channels=np.tile(np.arange(19),3)
            # Only one independently selected channel shifted per candidate window.
            original=pert[np.arange(len(pert)),channels,:].copy()
            rolled=np.roll(original,shift=64,axis=-1)
            if not np.allclose(np.sort(original,axis=-1),np.sort(rolled,axis=-1)):
                raise ValueError('Circular-shift spectrum/empirical amplitude invariant failed')
            pert[np.arange(len(pert)),channels,:]=rolled
            pp=[]
            with torch.inference_mode():
                for j in range(0,len(pert),128):
                    pp.extend(torch.softmax(model(torch.from_numpy(pert[j:j+128]).to(dev)),dim=1)[:,1].cpu().numpy())
            pp=np.asarray(pp).reshape(3,19)
            for j,rank in enumerate(['low','middle','high']):
                sign=1 if base[j]>=.5 else -1
                for c in range(19):
                    records.append({'subject_id':sid,'fold':fold,'qc_rank':rank,'npz_index':int(indices[positions[j]]),'start_sample':int(starts[positions[j]]),
                                    'channel_index_0based':c,'baseline_sz_prob':float(base[j]),'circular_shift_sz_prob':float(pp[j,c]),
                                    'predicted_class_probability_drop_roll':float(sign*(base[j]-pp[j,c]))})
        print('SHIFT fold',fold,'complete',flush=True)
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
    df=pd.DataFrame(records)
    keys=['subject_id','fold','qc_rank','npz_index','start_sample','channel_index_0based']
    if len(df)!=5757 or df.duplicated(keys).any():raise ValueError('Shift control incomplete')
    compare=old.merge(df,on=keys,how='outer',validate='one_to_one',indicator=True)
    if not compare._merge.eq('both').all():raise ValueError('Shift/mean-replacement window mapping mismatch')
    if np.max(abs(compare.baseline_sz_prob_x-compare.baseline_sz_prob_y))>2e-4:raise ValueError('Original probability mismatch in post-run merge')
    compare=compare.drop(columns=['_merge'])
    compare['abs_mean_replace']=compare.predicted_class_probability_drop.abs()
    compare['abs_roll']=compare.predicted_class_probability_drop_roll.abs()
    compare.to_csv(out/'phase12_mean_vs_shift_matched.csv',index=False)
    subj=compare.groupby(['subject_id','channel_index_0based'])[['abs_mean_replace','abs_roll']].mean().reset_index()
    summary=subj.groupby('channel_index_0based')[['abs_mean_replace','abs_roll']].mean().reset_index()
    summary.to_csv(out/'phase12_method_channel_summary.csv',index=False)
    corr=[]
    for sid,g in subj.groupby('subject_id'):
        rho=spearmanr(g.abs_mean_replace,g.abs_roll).statistic
        corr.append({'subject_id':sid,'channel_rank_agreement_mean_vs_roll':float(rho),'mean_abs_mean_replacement':float(g.abs_mean_replace.mean()),'mean_abs_roll':float(g.abs_roll.mean())})
    corr=pd.DataFrame(corr);corr.to_csv(out/'phase12_subject_perturbation_consistency.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4.5));ax.scatter(summary.abs_mean_replace,summary.abs_roll)
    for r in summary.itertuples(index=False):ax.annotate(str(int(r.channel_index_0based)),(r.abs_mean_replace,r.abs_roll),xytext=(3,3),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Mean absolute change: train-mean replacement',ylabel='Mean absolute change: half-window circular shift',title='Same 303 retained segments, distinct single-channel perturbations');plot(fig,out,'P12_F07_two_perturbation_channel_comparison')
    fig,ax=plt.subplots(figsize=(7,4.1));ax.hist(corr.channel_rank_agreement_mean_vs_roll,bins=18);ax.axvline(0,linestyle='--')
    ax.set(xlabel='Within-subject Spearman rank agreement (19 channels)',ylabel='Participants',title='How baseline-dependent is indexed channel sensitivity?');plot(fig,out,'P12_F08_perturbation_rank_agreement')
    (out/'provenance.json').write_text(json.dumps({'scope':'Exploratory supplementary input-perturbation pilot on same previously inspected TEST windows','n_subjects':101,'n_segments':303,'roll_channel_perturbations':5757,'shift_samples':64,'segment_samples':128,'method':'independently circular-shift one channel by half of the original 1-second segment; train-only normalization, 5 frozen original Phase4B checkpoints','interpretation':'Not independent validation, not SHAP, not clinical biomarkers. Shift introduces a nonphysiological wrap point. No full-subject forward occlusion.','model_sha':sha(modelpath),'folds_sha':sha(a.folds),'qc_sha':sha(a.qc_manifest)},indent=2))
    print('PASS Phase12 shift: 101 people, 303 identical windows, 5,757 no-training forwards')
    print('Subject-mean |change| for mean replacement vs shift:',corr[['mean_abs_mean_replacement','mean_abs_roll']].mean().to_dict())
    print('Median subject channel-ranking rho:',corr.channel_rank_agreement_mean_vs_roll.median())
if __name__=='__main__':main()
