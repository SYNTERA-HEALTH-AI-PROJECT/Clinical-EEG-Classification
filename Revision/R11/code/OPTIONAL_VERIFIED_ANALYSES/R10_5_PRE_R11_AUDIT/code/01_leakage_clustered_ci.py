#!/usr/bin/env python3
"""R03 leakage benchmark: mean per-run metrics, participant-clustered paired bootstrap.

No training and no access to raw EEG. Dataset ZIP files are named ASEEG_EC.zip,
ASEEG_EO.zip, ADFTD_BINARY.zip, ADFTD_THREECLASS.zip (or specified with --zip).

Estimand: arithmetic mean of the 150 independent model-run test metrics per arm.
Uncertainty: paired participant resampling, keeping the original 150-model
training/test assignment for each arm fixed. This is conditional on the
observed models/splits; it does NOT provide prospective-cohort uncertainty.
Multiclass AUROC: unweighted mean of class-vs-rest AUCs, if this agrees with
run_metrics.json; empirical MTDNet code might use another convention.
"""
import argparse, io, json, os, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

PROTOCOLS=['random_window','time_block','participant_disjoint']
DATASETS=['ASEEG_EC','ASEEG_EO','ADFTD_BINARY','ADFTD_THREECLASS']

def load_dataset(archive,dataset):
    records=[]; metrics=[]
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            if n.endswith('/run_metrics.json'):
                j=json.loads(z.read(n)); q=j['test_metrics']
                metrics.append({'dataset':dataset,'protocol':j['protocol'],'repeat':int(j['repeat']),
                                'fold':int(j['fold']),'seed':int(j['seed']),'accuracy':float(q['accuracy']),
                                'balanced_accuracy':float(q['balanced_accuracy']),
                                'auroc':float(q['auroc']) if q.get('auroc') is not None else np.nan})
            elif n.endswith('/test_subject_predictions.csv'):
                a=pd.read_csv(io.BytesIO(z.read(n)))
                for col in ['repeat','fold','seed','protocol','participant_id']:
                    if col not in a.columns: raise ValueError(f'Missing {col} in {n}')
                ycol='label' if 'label' in a else 'y_true'
                cols=['mean_probability'] if 'mean_probability' in a else [f'p{i}' for i in range(3 if dataset=='ADFTD_THREECLASS' else 2)]
                for row in a.itertuples(index=False):
                    s=row._asdict()
                    p=([1-float(s['mean_probability']),float(s['mean_probability'])] if 'mean_probability' in s
                       else [float(s[x]) for x in cols]);
                    records.append((str(s['participant_id']),int(s[ycol]),str(s['protocol']),int(s['repeat']),
                                    int(s['fold']),int(s['seed']),p))
    m=pd.DataFrame(metrics)
    for pr in PROTOCOLS:
        d=m[m.protocol.eq(pr)]
        if len(d)!=150:raise RuntimeError(f'{dataset}/{pr}: {len(d)} runs; expected 150')
    ids=sorted(set(x[0] for x in records)); index={v:i for i,v in enumerate(ids)}
    ys={x[0]:x[1] for x in records}
    if any(ys.get(x[0])!=x[1] for x in records):raise ValueError('Inconsistent labels')
    y=np.array([ys[i] for i in ids],dtype=int)
    runs=sorted(set((x[3],x[4],x[5]) for x in records))
    if len(runs)!=150:raise RuntimeError(f'Unexpected {len(runs)} rep/fold/seed runs')
    rindex={v:i for i,v in enumerate(runs)}
    k=3 if dataset=='ADFTD_THREECLASS' else 2
    mats={pr:np.full((150,len(ids),k),np.nan,dtype=np.float32) for pr in PROTOCOLS}
    for pid,label,pr,rep,fold,seed,p in records:
        ri=rindex[(rep,fold,seed)];ii=index[pid]
        if np.isfinite(mats[pr][ri,ii]).any():raise RuntimeError(f'Duplicate prediction {pid}/{pr}/{rep}/{fold}/{seed}')
        mats[pr][ri,ii]=p
    for pr,X in mats.items():
        if np.isnan(X).all(axis=(1,2)).any():raise RuntimeError('Empty run')
        if np.nanmax(np.abs(np.nansum(X,axis=2)[np.isfinite(X[:,:,0])]-1))>0.002:
            raise RuntimeError(f'Invalid probabilities for {dataset}/{pr}')
    return m,y,mats

def weighted_run_accuracies(X,y,w):
    avail=np.isfinite(X[:,:,0]); pred=np.argmax(np.where(np.isfinite(X),X,-np.inf),axis=2)
    correct=((pred==y[None,:]) & avail).astype(np.float32)
    numer=correct@w; den=avail.astype(np.float32)@w
    return float(np.nanmean(np.divide(numer,den,out=np.full_like(numer,np.nan),where=den>0)))

def precompute_auc_pair_matrix(X,y):
    """Return pairwise comparison tensors for one-vs-rest OvR weighted AUC."""
    numclasses=X.shape[2];res=[]
    for cls in range(numclasses):
        pos=np.where(y==cls)[0];neg=np.where(y!=cls)[0]
        score=X[:,:,cls]
        pp=score[:,pos,None];nn=score[:,None,neg]
        valid=np.isfinite(pp)&np.isfinite(nn)
        wins=np.where(valid,(pp>nn)+.5*(pp==nn),0).astype(np.float32)
        res.append((pos,neg,wins,valid.astype(np.float32)))
    return res

def weighted_aucs(tensor_list,w):
    class_aucs=[]
    for pos,neg,win,valid in tensor_list:
        wp=w[pos].astype(np.float32);wn=w[neg].astype(np.float32)
        n=np.einsum('i,rij,j->r',wp,win,wn,optimize=True)
        d=np.einsum('i,rij,j->r',wp,valid,wn,optimize=True)
        run_auc=np.divide(n,d,out=np.full(len(n),np.nan,dtype=np.float32),where=d>0)
        class_aucs.append(float(np.nanmean(run_auc)))
    return float(np.nanmean(class_aucs))

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--input-dir',type=Path,default=Path('.'))
    pa.add_argument('--output-dir',type=Path,required=True)
    pa.add_argument('--bootstrap',type=int,default=1000)
    pa.add_argument('--seed',type=int,default=9717);pa.add_argument('--zip',action='append',default=[],help='DATASET=/path/to/file.zip')
    a=pa.parse_args();out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    overrides=dict(s.split('=',1) for s in a.zip)
    run_rows=[];gaps=[];checks=[];rng=np.random.default_rng(a.seed)
    for ds in DATASETS:
        p=Path(overrides[ds]) if ds in overrides else a.input_dir/(ds+'.zip')
        if not p.is_file():
            print('MISSING',p);continue
        m,y,X=load_dataset(p,ds);N=len(y)
        cache={pr:precompute_auc_pair_matrix(X[pr],y) for pr in PROTOCOLS}
        w=np.ones(N,dtype=np.float32)
        empirical={pr:{'accuracy':weighted_run_accuracies(X[pr],y,w),
                       'auroc':weighted_aucs(cache[pr],w)} for pr in PROTOCOLS}
        for pr in PROTOCOLS:
            v=m[m.protocol.eq(pr)]
            run_rows.append({'dataset':ds,'protocol':pr,'n_models':len(v),'n_participants':N,
                             'mean_run_accuracy':v.accuracy.mean(),'mean_run_bacc':v.balanced_accuracy.mean(),
                             'mean_run_auroc_reported':v.auroc.mean(),
                             'mean_run_accuracy_recomputed':empirical[pr]['accuracy'],
                             'mean_run_ovr_auroc_recomputed':empirical[pr]['auroc']})
            checks.append({'dataset':ds,'protocol':pr,'accuracy_absolute_error':abs(v.accuracy.mean()-empirical[pr]['accuracy']),
                           'auroc_absolute_error':abs(v.auroc.mean()-empirical[pr]['auroc'])})
        if any(x['accuracy_absolute_error']>.002 for x in checks[-3:]):
            raise RuntimeError(f'{ds}: independent run Accuracy not matching recorded metrics')
        strat=np.unique(y)
        diffs={comp:{metric:[] for metric in ['accuracy','auroc']} for comp in ['random_window','time_block']}
        for b in range(a.bootstrap):
            sampled=np.concatenate([rng.choice(np.where(y==k)[0],size=int((y==k).sum()),replace=True) for k in strat])
            weight=np.bincount(sampled,minlength=N).astype(np.float32)
            baseacc=weighted_run_accuracies(X['participant_disjoint'],y,weight)
            baseauc=weighted_aucs(cache['participant_disjoint'],weight)
            for comp in diffs:
                diffs[comp]['accuracy'].append(weighted_run_accuracies(X[comp],y,weight)-baseacc)
                diffs[comp]['auroc'].append(weighted_aucs(cache[comp],weight)-baseauc)
            if (b+1)%100==0: print(ds,'bootstrap',b+1,'/',a.bootstrap,flush=True)
        for comp in diffs:
            for metric in ['accuracy','auroc']:
                v=np.array(diffs[comp][metric]);v=v[np.isfinite(v)]
                gaps.append({'dataset':ds,'contrast':comp+'_minus_participant_disjoint','metric':metric,
                             'point_difference':empirical[comp][metric]-empirical['participant_disjoint'][metric],
                             'ci025':np.quantile(v,.025) if len(v) else np.nan,
                             'ci975':np.quantile(v,.975) if len(v) else np.nan,
                             'valid_bootstrap':len(v),'n_participants':N,
                             'bootstrap_unit':'participant_id','n_models_per_arm':150,
                             'estimand':'Mean per-model test score across fixed 10x5x3 assignments'})
        print('COMPLETED',ds,flush=True)
    pd.DataFrame(run_rows).to_csv(out/'R03_run_level_protocol_scores.csv',index=False)
    pd.DataFrame(gaps).to_csv(out/'R03_leakage_gaps_participant_clustered_CI.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'R03_independent_metric_reconciliation.csv',index=False)
    print('SAVED',out)
if __name__=='__main__':main()
