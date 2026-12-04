"""Phase 9A: instant, read-only subject-level QC audit and paper figures.

Uses actual Phase 4A/4B result archives. No GPU, no new training or split search.
Retains the original units of analysis: participants, not overlapping EEG windows.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_csv(z, name):
    with zipfile.ZipFile(z) as f:
        return pd.read_csv(io.BytesIO(f.read(name)))


def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576), b''):h.update(b)
    return h.hexdigest()


def save_fig(fig,out,name):
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)


def ci_diff(d, col, group='diagnosis', a='SZ', b='HC', seed=2026, B=2000):
    x=d.loc[d[group]==a,col].to_numpy(float);y=d.loc[d[group]==b,col].to_numpy(float)
    if not len(x) or not len(y):raise ValueError('Empty comparison')
    rng=np.random.default_rng(seed)
    z=np.empty(B)
    for i in range(B):z[i]=rng.choice(x,len(x),replace=True).mean()-rng.choice(y,len(y),replace=True).mean()
    return dict(n_a=len(x),n_b=len(y),mean_a=float(x.mean()),mean_b=float(y.mean()),diff=float(x.mean()-y.mean()),ci_low=float(np.percentile(z,2.5)),ci_high=float(np.percentile(z,97.5)))


def main():
    a=argparse.ArgumentParser();a.add_argument('--qc-zip',required=True);a.add_argument('--phase4b-zip',required=True);a.add_argument('--out',required=True);a=a.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    q=read_csv(a.qc_zip,'qc_mapped_segment_manifest.csv')
    subj=read_csv(a.qc_zip,'qc_subject_retention.csv')
    p=read_csv(a.phase4b_zip,'OOF_subject_predictions.csv')
    if len(q)!=60417 or len(subj)!=101 or len(p)!=101 or q.subject_id.nunique()!=101 or q.duplicated(['subject_id','npz_index']).any():raise ValueError('Source QC cohort/index mismatch')
    expected={'KEEP_AUDITED':54754,'REJECT_PHASE1':5655,'UNASSESSED':8}
    found=q.qc_status.value_counts().to_dict()
    if found!=expected or (q.retained_qc.astype(bool)!=q.qc_status.eq('KEEP_AUDITED')).any():raise ValueError('QC status/retained mismatch')
    if subj.subject_id.duplicated().any() or p.subject_id.duplicated().any() or set(subj.subject_id)!=set(p.subject_id):raise ValueError('Subject duplication/mismatch')
    # Invariant: aggregate QC decisions must agree with the existing original report.
    c=q.groupby(['subject_id','qc_status']).size().unstack(fill_value=0)
    for k in expected:
        if (subj.set_index('subject_id')[k].astype(int).sort_index()!=c[k].sort_index()).any():raise ValueError(f'QC subject accounting differs: {k}')
    d=subj.merge(p[['subject_id','n_windows','label','fold','mean_probability','majority_probability']],on='subject_id',suffixes=('','_model'),validate='one_to_one')
    if (d.KEEP_AUDITED!=d.n_windows).any() or (d.label!=d.label_model).any():raise ValueError('Phase4B test predictions not aligned with QC/labels')
    if (d.total!=(d.KEEP_AUDITED+d.REJECT_PHASE1+d.UNASSESSED)).any():raise ValueError('QC total mismatch')
    if not np.allclose(d.retention_rate,d.KEEP_AUDITED/d.total,atol=1e-10):raise ValueError('Retention mismatch')
    if not ((d.diagnosis.eq('SZ'))==(d.label==1)).all():raise ValueError('Diagnosis/label mapping mismatch')
    if d.sex.isna().any() or not set(d.sex).issubset({'F','M'}):raise ValueError('Missing/unsupported sex category in source')
    if set(d.diagnosis.value_counts().to_dict().items())!={('HC',50),('SZ',51)}:raise ValueError('Diagnosis count mismatch')
    for which in ['mean','majority']:
        d[f'{which}_correct']=( (d[f'{which}_probability'].to_numpy(float)>=.5).astype(int)==d.label.to_numpy(int)).astype(int)
    d['mean_margin_abs']=abs(d.mean_probability.astype(float)-.5)
    d.to_csv(out/'qc_subject_model_relationship.csv',index=False)
    summary=d.groupby(['diagnosis','sex'],sort=True).agg(n=('subject_id','size'),retention_mean=('retention_rate','mean'),retention_median=('retention_rate','median'),retention_min=('retention_rate','min'),retention_max=('retention_rate','max'),mean_accuracy=('mean_correct','mean'),majority_accuracy=('majority_correct','mean')).reset_index()
    summary.to_csv(out/'qc_groups_subject_unit.csv',index=False)
    contrasts=[]
    for name,part in [('overall',d),('female',d[d.sex=='F']),('male',d[d.sex=='M'])]:
        z=ci_diff(part,'retention_rate');z['stratum']=name;contrasts.append(z)
    pd.DataFrame(contrasts)[['stratum','n_a','n_b','mean_a','mean_b','diff','ci_low','ci_high']].to_csv(out/'qc_retention_subject_bootstrap.csv',index=False)
    associations=[]
    for group,sub in [('all',d),('HC',d[d.diagnosis=='HC']),('SZ',d[d.diagnosis=='SZ'])]:
        for val in ['mean_correct','majority_correct','mean_margin_abs']:
            rho,pv=spearmanr(sub.retention_rate,sub[val]);associations.append(dict(subgroup=group,metric=val,n=len(sub),spearman_rho=float(rho),exploratory_p=float(pv)))
    pd.DataFrame(associations).to_csv(out/'qc_retention_prediction_associations_exploratory.csv',index=False)
    flagged=d.sort_values('retention_rate').head(12)[['subject_id','diagnosis','sex','total','KEEP_AUDITED','REJECT_PHASE1','UNASSESSED','retention_rate','mean_correct','majority_correct']]
    flagged.to_csv(out/'qc_low_retention_subjects_for_manual_review.csv',index=False)
    # Blinded, sparse (>=5 s apart), status-balanced spot-check candidates.
    # This creates a practical independent review sheet; it does NOT assert review occurred.
    rng_review=np.random.default_rng(20260929)
    review=[]
    for sid,g in q.groupby('subject_id',sort=True):
        for status in ['KEEP_AUDITED','REJECT_PHASE1']:
            cand=g[g.qc_status==status].sort_values('npz_index')
            if cand.empty:continue
            # Select no more than three candidates per status per subject.
            selected=[]
            for j in rng_review.permutation(len(cand)):
                v=cand.iloc[int(j)]
                if all(abs(int(v.start_sample)-int(old.start_sample))>=640 for old in selected):
                    selected.append(v)
                if len(selected)==3:break
            for v in selected:
                rid=hashlib.sha256(f'{sid}:{int(v.npz_index)}:phase9'.encode()).hexdigest()[:16]
                review.append(dict(review_id=rid,subject_id=sid,npz_index=int(v.npz_index),start_sample=int(v.start_sample),qc_status=status))
    review=pd.DataFrame(review).sample(frac=1,random_state=20260929).reset_index(drop=True)
    review[['review_id','subject_id','npz_index','start_sample']].to_csv(out/'qc_blinded_spotcheck_to_review.csv',index=False)
    review[['review_id','qc_status']].to_csv(out/'qc_spotcheck_answer_key_keep_separate.csv',index=False)

    # Independent figure files; interpret overlapping windows only as descriptive counts.
    fig,ax=plt.subplots(figsize=(7.4,4.3))
    for lab in ['HC','SZ']:
        ax.hist(d[d.diagnosis==lab].retention_rate*100,bins=np.linspace(0,100,16),alpha=.55,label=f'{lab} (participants)',edgecolor='white')
    ax.set(xlabel='Retained 1-s windows per participant (%)',ylabel='Number of participants',title='Strict-QC retention across participants');ax.legend();save_fig(fig,out,'P9_F01_subject_retention_histogram')
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    names=[f'{diag} / {sex}' for diag,sex in [('HC','F'),('HC','M'),('SZ','F'),('SZ','M')]]
    arr=[d[(d.diagnosis==dg)&(d.sex==sx)].retention_rate.to_numpy()*100 for dg,sx in [('HC','F'),('HC','M'),('SZ','F'),('SZ','M')]]
    ax.boxplot(arr,tick_labels=names,showmeans=True,showfliers=True);ax.set(ylabel='Retained windows per participant (%)',title='Retention by diagnosis and recorded sex',ylim=(0,105));save_fig(fig,out,'P9_F02_retention_by_group')
    fig,ax=plt.subplots(figsize=(7.2,4.3));rng=np.random.default_rng(2026)
    for lab in ['HC','SZ']:
        t=d[d.diagnosis==lab];jy=rng.uniform(-.035,.035,len(t));ax.scatter(t.retention_rate*100,t.mean_correct+jy,alpha=.7,label=f'{lab} (n={len(t)})')
    ax.set(xlabel='Retained 1-s windows per participant (%)',ylabel='Phase 4B mean-probability decision correct (0 / 1)',title='Descriptive QC retention and held-out prediction',yticks=[0,1],ylim=(-.13,1.13));ax.legend();save_fig(fig,out,'P9_F03_retention_vs_correctness')
    fig,ax=plt.subplots(figsize=(6.6,3.8));ax.bar(list(expected),[expected[k] for k in expected]);ax.set(ylabel='1-s overlapping windows (descriptive)',title='Phase 4A audited status counts');ax.tick_params(axis='x',labelrotation=15);save_fig(fig,out,'P9_F04_qc_status_counts')
    fig,ax=plt.subplots(figsize=(7,4.2))
    levels=['HC','SZ'];x=np.arange(2);means=[d[d.diagnosis==l].retention_rate.mean()*100 for l in levels]
    ax.bar(x,means,width=.55);ax.set(xticks=x,xticklabels=[f'{l} (n={sum(d.diagnosis==l)})' for l in levels],ylabel='Mean subject-level retention (%)',ylim=(0,105),title='Group retention: participant is the unit');save_fig(fig,out,'P9_F05_subject_mean_retention')

    tex=[r'\begin{table}[t]',r'\centering',r'\caption{Subject-level retention of audited EEG windows under the frozen strict-QC policy. Descriptive analysis; the 1-s windows overlap and are not independent observations.}',r'\label{tab:phase9_retention}',r'\begin{tabular}{lrrrr}',r'\hline',r'Group & Participants & Mean retained (\%) & Median (\%) & Range (\%) \\',r'\hline']
    for row in summary.itertuples(index=False):tex.append(f'{row.diagnosis} / {row.sex} & {row.n} & {100*row.retention_mean:.2f} & {100*row.retention_median:.2f} & {100*row.retention_min:.2f}--{100*row.retention_max:.2f} '+r'\\')
    tex+= [r'\hline',r'\end{tabular}',r'\end{table}']
    (out/'copy_inside_main_tex_phase9_retention.tex').write_text('\n'.join(tex)+'\n')
    data={'status':'COMPLETE_READ_ONLY_NO_NEW_TRAINING','subjects':101,'class_counts':d.diagnosis.value_counts().to_dict(),'qc_window_counts':expected,'overall_hc_vs_sz_retention':contrasts[0], 'source_hashes':{str(Path(a.qc_zip).name):sha(a.qc_zip),str(Path(a.phase4b_zip).name):sha(a.phase4b_zip)},'warnings':['The original 5-s QC decision was mapped by overlap to 1-s windows; this is not an independent clinical artifact ground truth.','The 1-s windows overlap by 0.5s: use subject-level inference, not window-wise p-values.','Phase4B checkpoint and QC selection differ from all-window; do not claim causal QC gain.','Group/retention-outcome associations are exploratory and cannot establish diagnosis-independent signal quality.']}
    (out/'phase9_audit.json').write_text(json.dumps(data,indent=2))
    (out/'READ_ME_FIRST.md').write_text('## Phase 9 FAST audit — existing results only\n\nAll tables and figures reflect the uploaded original Phase4A QC manifest and Phase4B held-out subject predictions. Five publication-candidate figures as PNG (300dpi) and SVG are supplied. No new training or re-splitting. QC status was mapped from a 5s policy; it is not independently verified artifact annotation. Subgroup comparisons, 95% participant bootstrap interval, and correlations are exploratory on repeatedly inspected ASEEG subjects. The separate optional waveform script must run on original NPZs to learn a frozen candidate continuous audit-agreement score. No SHAP, AD validation or clinical signal-quality claim yet.\n')
    print('PASS Phase9A verified 101 subjects / 60417 windows / counts',expected)
    print('REPORT',out,'FIGURES',len(list(out.glob('*.png'))),'GROUPS',summary.to_dict('records'))
    print('Retention SZ-HC mean difference',contrasts[0])

if __name__=='__main__':main()
