"""Phase 9B: optional ONE-PASS raw-window features + grouped QC-label agreement.

No neural backbone training, no new subject splits, no direct use of disease labels/sex
in training. Uses existing 5s-to-1s audited KEEP/REJECT decisions as a PROXY target,
NOT an independent expert/clinical signal-quality ground truth. Report exploratory.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES=[
 'log_median_rms','log_p95_rms','log_median_peak_to_peak',
 'log_median_abs_temporal_diff','log_max_to_median_rms',
 'log_max_diff_to_typical_diff','relative_low_dynamic_channel_fraction',
 'exact_flat_step_fraction','nonfinite_fraction'
]


def read_csv(z,name):
    with zipfile.ZipFile(z) as zz:return pd.read_csv(io.BytesIO(zz.read(name)))


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''):h.update(b)
    return h.hexdigest()


def plot(fig,out,name):
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)


def raw_features(arr):
    """Fixed scale-descriptive features, not medically validated artifact rules.

    Shape: [windows,19,128], original exported preprocessed ASEEG amplitudes;
    no fixed microvolt threshold is assumed because original units/referencing need audit.
    """
    x=np.asarray(arr,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(19,128):raise ValueError(f'Expected (N,19,128), got {x.shape}')
    missing=~np.isfinite(x)
    nanrate=missing.mean(axis=(1,2))
    x=np.nan_to_num(x,nan=0,posinf=0,neginf=0)
    x=np.clip(x,-1e6,1e6)
    eps=1e-8
    rms=np.sqrt(np.mean(x*x,axis=2))
    pp=np.ptp(x,axis=2)
    dx=np.abs(np.diff(x,axis=2))
    mean_diff=dx.mean(axis=2)
    max_rms=rms.max(axis=1)
    median_rms=np.median(rms,axis=1)
    median_diff=np.median(mean_diff,axis=1)
    med_pp=np.median(pp,axis=1)
    low=(pp < (0.03 * med_pp[:,None])).mean(axis=1)
    # All-zero windows have no signal; separately counted by exact flat fraction.
    z=np.column_stack([
        np.log1p(median_rms),
        np.log1p(np.quantile(rms,.95,axis=1)),
        np.log1p(med_pp),
        np.log1p(median_diff),
        np.log((max_rms+eps)/(median_rms+eps)),
        np.log((dx.max(axis=(1,2))+eps)/(median_diff+eps)),
        low,
        (dx==0).mean(axis=(1,2)),
        nanrate
    ]).astype(np.float32)
    if not np.isfinite(z).all():raise ValueError('Nonfinite feature output')
    return z


def extract_once(root,q,cache,force=False):
    cache=Path(cache);meta=cache.with_suffix('.meta.json');root=Path(root)
    paths={sid:root/'subjects'/f'{sid}.npz' for sid in sorted(q.subject_id.unique())}
    missing=[str(p) for p in paths.values() if not p.is_file()]
    if missing:raise FileNotFoundError('Missing all-window subject NPZ, first examples: '+str(missing[:5]))
    # Cheap cache invalidation + manifest/hash validation; no repeated NPZ load if unchanged.
    fingerprint={s:[p.stat().st_size,p.stat().st_mtime_ns] for s,p in paths.items()}
    ids=q[['subject_id','npz_index','start_sample']].sort_values(['subject_id','npz_index']).reset_index(drop=True)
    fp={'source_root':str(root.resolve()),'source_file_size_mtime_ns':fingerprint,'q_index_hash':hashlib.sha256(ids.to_csv(index=False).encode()).hexdigest(), 'features':FEATURES}
    if cache.exists() and meta.exists() and not force and json.loads(meta.read_text())==fp:
        d=pd.read_csv(cache)
        if len(d)==len(q) and d[['subject_id','npz_index','start_sample']].equals(ids) and set(FEATURES).issubset(d.columns):
            print('USING EXISTING FEATURE CACHE',cache,flush=True);return d
    rows=[]
    for i,(sid,path) in enumerate(paths.items(),1):
        z=q[q.subject_id==sid].sort_values('npz_index')
        with np.load(path,allow_pickle=False) as npz:
            X=npz['X'];starts=npz['starts'];f=npz['sfreq']; lab=npz['label']
            if np.asarray(X).shape[1:]!=(19,128) or float(f)!=128:raise ValueError(f'NPZ bad input: {sid}')
            if int(lab)!=int(z.label.iloc[0]) or int(lab)!=int(str(sid).startswith('sz')):raise ValueError(f'NPZ diagnosis mismatch: {sid}')
            if (len(X)!=len(z) or not np.array_equal(z.npz_index.to_numpy(),np.arange(len(X))) or
                not np.array_equal(z.start_sample.to_numpy(),starts)):
                raise ValueError(f'Index/timing misalignment: {sid}')
            h=raw_features(X)
        b=z[['subject_id','npz_index','start_sample']].copy()
        for j,name in enumerate(FEATURES):b[name]=h[:,j]
        rows.append(b)
        if i%20==0 or i==len(paths):print('FEATURES',i,'/',len(paths),'subjects',flush=True)
    d=pd.concat(rows,ignore_index=True).sort_values(['subject_id','npz_index']).reset_index(drop=True)
    if len(d)!=60417 or not d[['subject_id','npz_index','start_sample']].equals(ids):raise ValueError('Feature audit failed')
    cache.parent.mkdir(parents=True,exist_ok=True)
    d.to_csv(cache,index=False);meta.write_text(json.dumps(fp,indent=2))
    print('SAVED REUSABLE FEATURE CACHE',cache,flush=True)
    return d


def metrics(df,score):
    y=df.qc_status.eq('KEEP_AUDITED').astype(int).to_numpy()
    score=np.asarray(score,float)
    if len(score)!=len(y) or not np.isfinite(score).all():raise ValueError('Score missing')
    reject=1-y
    return dict(n_windows=len(df),n_subjects=df.subject_id.nunique(),keep_rate=float(y.mean()),
        audit_keep_auc=float(roc_auc_score(y,score)) if len(set(y))==2 else None,
        audit_reject_average_precision=float(average_precision_score(reject,1-score)) if reject.sum()>0 else None,
        brier_audit_keep=float(brier_score_loss(y,score)),
        n_within_subject_aucs=int(sum((g.qc_status.nunique()==2) for _,g in df.groupby('subject_id'))))


def main():
    ap=argparse.ArgumentParser()
    for key in ['root','folds','qc-zip','phase4b-zip','out','cache']:
        ap.add_argument('--'+key,required=True)
    ap.add_argument('--force-features',action='store_true');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    q=read_csv(a.qc_zip,'qc_mapped_segment_manifest.csv');s=read_csv(a.qc_zip,'qc_subject_retention.csv')
    b=read_csv(a.phase4b_zip,'OOF_subject_predictions.csv')
    if (len(q)!=60417 or q.subject_id.nunique()!=101 or q.duplicated(['subject_id','npz_index']).any() or
        q.qc_status.value_counts().to_dict()!={'KEEP_AUDITED':54754,'REJECT_PHASE1':5655,'UNASSESSED':8} or
        (q.retained_qc.astype(bool)!=q.qc_status.eq('KEEP_AUDITED')).any()):raise ValueError('Frozen QC input mismatch')
    with zipfile.ZipFile(a.phase4b_zip) as z:pr=json.loads(z.read('provenance.json'))
    if sha(a.folds)!=pr['folds_sha256']:
        raise ValueError('Provided fold CSV does not match Phase4B original SHA256')
    f=pd.read_csv(a.folds)
    if (len(f)!=505 or f.duplicated(['outer_fold','subject_id']).any() or set(f.outer_fold)!=set(range(1,6)) or
        set(f.role)!={'train','val','test'} or not (f.groupby('subject_id').role.apply(lambda x:sum(x=='test'))==1).all()):
        raise ValueError('Original 5-fold subject assignment invalid')
    if set(q.subject_id)!=set(f.subject_id) or len(s)!=101 or len(b)!=101:raise ValueError('Original cohort mismatch')
    # Assert manifest fold is the held-out test fold for each subject.
    held=f.loc[f.role=='test',['subject_id','outer_fold']].set_index('subject_id').outer_fold
    if not q.groupby('subject_id').fold.first().astype(int).sort_index().equals(held.astype(int).sort_index()):
        raise ValueError('QC manifest fold assignment does not match original held-out split')
    z=extract_once(a.root,q,a.cache,a.force_features)
    d=q.merge(z,on=['subject_id','npz_index','start_sample'],how='left',validate='one_to_one',indicator=True)
    if len(d)!=60417 or not d._merge.eq('both').all() or d[FEATURES].isna().any().any():raise ValueError('QC/feature join failed')
    d=d.drop(columns=['_merge']);d=d[d.qc_status.isin(['KEEP_AUDITED','REJECT_PHASE1'])].copy()
    cv=[];oof=[];coefs=[]
    for fold in range(1,6):
        ff=f[f.outer_fold==fold].set_index('subject_id').role
        rr=d.subject_id.map(ff)
        if rr.isna().any():raise ValueError('Missing fold role')
        train=d[rr.eq('train')].copy();val=d[rr.eq('val')].copy();test=d[rr.eq('test')].copy()
        if len(test)==0 or test.subject_id.nunique()!=held.value_counts().loc[fold]:raise ValueError('Test fold mismatch')
        ytrain=train.qc_status.eq('KEEP_AUDITED').astype(int).to_numpy()
        if len(np.unique(ytrain))!=2:raise ValueError('QC labels cannot fit logistic on training subjects')
        # Equal total influence for each training participant; no use of diagnosis, sex or test QC labels for fitting.
        counts=train.subject_id.value_counts();sw=(1.0/train.subject_id.map(counts).to_numpy(dtype=float))
        sw=sw*(len(train)/sw.sum())
        model=Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('clf',LogisticRegression(C=1.0,solver='lbfgs',max_iter=300,random_state=2026))])
        model.fit(train[FEATURES].to_numpy(),ytrain,clf__sample_weight=sw)
        for role,sub in [('val',val),('test',test)]:
            prob=model.predict_proba(sub[FEATURES].to_numpy())[:,1]
            r=metrics(sub,prob);r.update(fold=fold,role=role,constant_train_prior=float(np.average(ytrain,weights=sw)))
            r['brier_prior_constant']=float(brier_score_loss(sub.qc_status.eq('KEEP_AUDITED'),np.full(len(sub),r['constant_train_prior'])))
            cv.append(r)
            if role=='test':
                pred=sub[['subject_id','npz_index','start_sample','fold','label','qc_status']].copy()
                pred['audit_keep_proxy_score']=prob
                oof.append(pred)
        coefs +=[dict(fold=fold,feature=nm,standardized_coefficient=float(v)) for nm,v in zip(FEATURES,model.named_steps['clf'].coef_[0])]
        print('GROUPED CV FOLD',fold,'n test people',test.subject_id.nunique(),'audit keep AUC',r['audit_keep_auc'],flush=True)
    pd.DataFrame(cv).to_csv(out/'quality_proxy_fold_metrics.csv',index=False)
    pd.DataFrame(coefs).to_csv(out/'quality_proxy_train_fold_coefficients.csv',index=False)
    oo=pd.concat(oof,ignore_index=True)
    if len(oo)!=60409 or oo.duplicated(['subject_id','npz_index']).any() or oo.subject_id.nunique()!=101 or not np.isfinite(oo.audit_keep_proxy_score).all():
        raise ValueError('Incomplete OOF QC-score coverage')
    oo.to_csv(out/'quality_proxy_OOF_windows.csv',index=False)
    subject=[]
    for sid,g in oo.groupby('subject_id'):
        mm=metrics(g,g.audit_keep_proxy_score.to_numpy()); mm.update(subject_id=sid,diagnosis='SZ' if int(g.label.iloc[0]) else 'HC',fold=int(g.fold.iloc[0]),avg_audit_keep_proxy=float(g.audit_keep_proxy_score.mean()),median_audit_keep_proxy=float(g.audit_keep_proxy_score.median()))
        subject.append(mm)
    subject=pd.DataFrame(subject).merge(s[['subject_id','sex','retention_rate','KEEP_AUDITED','REJECT_PHASE1','UNASSESSED']],on='subject_id',validate='one_to_one')
    subject=subject.merge(b[['subject_id','mean_probability','majority_probability']],on='subject_id',validate='one_to_one')
    subject['mean_prediction_correct']=((subject.mean_probability>=.5)==subject.diagnosis.eq('SZ')).astype(int)
    subject.to_csv(out/'quality_proxy_subject_scores.csv',index=False)
    gr=subject.groupby(['diagnosis','sex']).agg(n=('subject_id','size'),mean_retention=('retention_rate','mean'),mean_proxy=('avg_audit_keep_proxy','mean'),median_proxy=('avg_audit_keep_proxy','median'),mean_prediction_accuracy=('mean_prediction_correct','mean')).reset_index()
    gr.to_csv(out/'quality_proxy_diagnosis_sex_descriptive.csv',index=False)
    relation=[]
    for field in ['retention_rate','mean_prediction_correct']:
        v,p=spearmanr(subject.avg_audit_keep_proxy,subject[field]);relation.append(dict(subject_measure=field,spearman_rho=float(v),exploratory_p=float(p),n=101))
    pd.DataFrame(relation).to_csv(out/'quality_proxy_subject_associations_exploratory.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4))
    z=pd.DataFrame(cv);t=z[z.role=='test'];ax.bar([str(i) for i in t.fold],t.audit_keep_auc);ax.axhline(.5,ls='--',color='gray');ax.set(xlabel='Held-out subject fold',ylabel='AUC for matching prior audit KEEP decision',ylim=(0,1),title='Train-only QC proxy agreement by unseen participants');plot(fig,out,'P9_F06_grouped_QC_agreement_AUC')
    fig,ax=plt.subplots(figsize=(7,4))
    for k,lab in [('KEEP_AUDITED','Prior audit: kept'),('REJECT_PHASE1','Prior audit: rejected')]:
        v=oo.loc[oo.qc_status==k,'audit_keep_proxy_score'].to_numpy();ax.hist(v,bins=22,alpha=.5,density=True,label=f'{lab} ({len(v):,} overlapping windows)')
    ax.set(xlabel='OOF audit-KEEP proxy score (not clinical quality)',ylabel='Descriptive density',title='Score distribution under pre-existing audited decisions');ax.legend();plot(fig,out,'P9_F07_QC_proxy_score_distribution')
    fig,ax=plt.subplots(figsize=(7,4))
    grps=[subject[(subject.diagnosis==dg)&(subject.sex==sx)].avg_audit_keep_proxy.to_numpy() for dg,sx in [('HC','F'),('HC','M'),('SZ','F'),('SZ','M')]]
    ax.boxplot(grps,tick_labels=['HC / F','HC / M','SZ / F','SZ / M'],showmeans=True)
    ax.set(xlabel='Diagnosis / recorded sex',ylabel='Mean OOF audit-KEEP proxy per person',title='Subject-level confounding check');plot(fig,out,'P9_F08_QC_proxy_diagnosis_sex')
    fig,ax=plt.subplots(figsize=(7,4))
    ax.scatter(subject.retention_rate*100,subject.avg_audit_keep_proxy,alpha=.65)
    ax.set(xlabel='Retained audited windows per participant (%)',ylabel='Mean OOF proxy score per participant',title='Relation to original QC policy (descriptive)');plot(fig,out,'P9_F09_QC_proxy_vs_retention')
    prov={'status':'EXPLORATORY_PROXY_AUDIT_AGREEMENT_NO_CLINICAL_QUALITY_CLAIM','cohort':101,'folds':5,'audited_windows_scored':60409,'unassessed_excluded':8,'model':'Imputer+StandardScaler+LogisticRegression(C=1), train-only, equal subject total weight; fixed hyperparameters','features':FEATURES,'no_sex_or_diagnosis_predictors':True,'original_fold_sha256':sha(a.folds),'source_qc_zip_sha256':sha(a.qc_zip),'original_npz_root':str(Path(a.root).resolve()),'warning':'5-s audit labels propagated by overlap to 1-s/0.5-s-hop windows; not an independent artifact standard. Repeated development on ASEEG prevents confirmatory novelty claims. Score is an audit-agreement proxy, not calibrated or clinically validated quality.'}
    (out/'quality_proxy_provenance.json').write_text(json.dumps(prov,indent=2))
    (out/'READ_ME_FIRST.md').write_text('Phase 9B: train-only subject-independent prediction of pre-existing Phase1 auditory QC decision (mapped to overlapping 1s windows). The score is a candidate continuous audit-agreement proxy, not independently rated artifact quality. No EEG encoder or disease classifier retrained; no parameter chosen using Phase4B test accuracy. 8 unassessed windows are not scored. Use subject unit for inference; windows overlap and are not independent. All results exploratory on previously inspected ASEEG, not an independently validated quality-driven classifier.\n')
    print('PASS 101 participants, 5 heldout folds, 60409 QC-assessed windows. Figures:',len(list(out.glob('P9_F*.png'))),flush=True)

if __name__=='__main__':main()
