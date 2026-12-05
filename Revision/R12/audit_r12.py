#!/usr/bin/env python3
"""No-training, read-only audit of raw R12 predictions against the archived R03 reference.
Usage: python audit_r12.py --r12-raw <zip> --r12-report <zip> --r03 <csv> --out <dir>
"""
import argparse, io, json, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, accuracy_score, brier_score_loss

def load_predictions(path):
    chunks=[];done=[]
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith('/test_predictions.csv'):
                chunks.append(pd.read_csv(io.BytesIO(z.read(n))))
            if n.endswith('/DONE.json'):
                done.append(json.loads(z.read(n)))
    if not chunks: raise ValueError('No test_predictions.csv found in '+str(path))
    return pd.concat(chunks, ignore_index=True), done

def stats(df, ycol):
    out=[]
    for (rep,seed),g in df.groupby(['repeat','seed']):
        y=g[ycol].to_numpy().astype(int);p=g.p1.to_numpy().astype(float)
        out.append(dict(repeat=int(rep),seed=int(seed),n=len(g),bacc=balanced_accuracy_score(y,p>=.5),accuracy=accuracy_score(y,p>=.5),auroc=roc_auc_score(y,p),brier=brier_score_loss(y,p)))
    return pd.DataFrame(out)

def run(rawzip, reportzip, r03file, outdir):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    r12,done=load_predictions(rawzip)
    if r03file.suffix.lower()=='.zip':
        with zipfile.ZipFile(r03file) as z:
            cand=[n for n in z.namelist() if n.endswith('R03_ADFTD_repeated_cv_predictions.csv')]
            if not cand: raise ValueError('R03 reference predictions missing in '+str(r03file))
            r03=pd.read_csv(io.BytesIO(z.read(cand[0])))
    else: r03=pd.read_csv(r03file)
    r03=r03[r03.task.eq('ADFTD_BINARY')].copy()
    r12=r12[r12.task.eq('ADFTD_BINARY')].copy()
    for col in ['repeat','fold','seed']:
        r03[col]=pd.to_numeric(r03[col]);r12[col]=pd.to_numeric(r12[col])
    none=r12[r12.arm=='none'].copy();shuf=r12[r12.arm=='shuffle_on'].copy()
    def keymap(df):return df.groupby(['repeat','seed','fold']).participant_id.agg(lambda x:frozenset(map(str,x))).to_dict()
    a,b,c=keymap(r03),keymap(none),keymap(shuf)
    keys=sorted(set(a)&set(b)&set(c))
    overlaps=[]
    for rep,seed,fold in keys:
        k=(rep,seed,fold)
        overlaps.append(dict(repeat=int(rep),seed=int(seed),fold=int(fold),r03_count=len(a[k]),r12_count=len(b[k]),overlap_count=len(a[k]&b[k]),r03_equals_r12=a[k]==b[k],r12_arms_same=b[k]==c[k],expected_random_overlap=len(a[k])*len(b[k])/65))
    ov=pd.DataFrame(overlaps);ov.to_csv(out/'R03_R12_SPLIT_COMPARISON.csv',index=False)
    quality={
      'r12_job_files':len(done),'r12_prediction_rows':len(r12),'r12_unique_participants':r12.participant_id.nunique(),
      'r03_prediction_rows_binary':len(r03),'r03_unique_participants':r03.participant_id.nunique(),
      'same_participant_id_set':set(r03.participant_id)==set(r12.participant_id),
      'shared_repeat_seed_fold_keys':len(keys),'identical_r03_r12_splits':int(ov.r03_equals_r12.sum()),
      'identical_r12_arm_splits':int(ov.r12_arms_same.sum()),
      'mean_overlap_per_fold':float(ov.overlap_count.mean()),
      'minimum_overlap_per_fold':int(ov.overlap_count.min()),
      'maximum_overlap_per_fold':int(ov.overlap_count.max()),
      'r03_unique_test_splits':int(r03.groupby(['repeat','fold']).participant_id.agg(lambda s:tuple(sorted(s))).nunique()),
      'r12_unique_test_splits':int(none.groupby(['repeat','fold']).participant_id.agg(lambda s:tuple(sorted(s))).nunique()),
      'r12_matched_arm_rows':int(r12.groupby(['repeat','seed','fold','participant_id']).arm.nunique().eq(2).sum()),
      'label_disagreements':0,
    }
    label03=r03[['participant_id','y']].drop_duplicates().set_index('participant_id')['y']
    label12=r12[['participant_id','y_true']].drop_duplicates().set_index('participant_id')['y_true']
    common=label03.index.intersection(label12.index)
    quality['label_disagreements']=int((label03.loc[common].astype(int)!=label12.loc[common].astype(int)).sum())
    scores=[]
    for name,d,y in [('R03_primary',r03,'y'),('R12_none',none,'y_true'),('R12_shuffle_on',shuf,'y_true')]:
        s=stats(d,y);s['experiment']=name;scores.append(s)
    scores=pd.concat(scores,ignore_index=True);scores.to_csv(out/'R03_R12_METRICS_PER_RUN.csv',index=False)
    avg=scores.groupby('experiment')[['bacc','accuracy','auroc','brier']].mean().reset_index();avg.to_csv(out/'R03_R12_MEAN_METRICS.csv',index=False)
    paired=none.merge(shuf,on=['repeat','fold','seed','participant_id'],suffixes=('_none','_shuffle'),validate='one_to_one')
    quality['r12_arm_label_disagreements']=int((paired.y_true_none!=paired.y_true_shuffle).sum())
    existing=[]
    with zipfile.ZipFile(reportzip) as z:
        if 'R12_AUDIT_SUMMARY.json' in z.namelist():existing=json.loads(z.read('R12_AUDIT_SUMMARY.json'))
    if existing:
        quality['published_r12_none_bacc']=existing['metrics']['bacc__none']['mean']
        quality['published_r12_shuffle_bacc']=existing['metrics']['bacc__shuffle_on']['mean']
        quality['reported_ci_diff_95']= [existing['metrics']['bacc__shuffle_on_minus_none']['ci95_low'],existing['metrics']['bacc__shuffle_on_minus_none']['ci95_high']]
    (out/'R12_AUDIT.json').write_text(json.dumps(quality,indent=2,ensure_ascii=False),encoding='utf-8')
    d=avg.set_index('experiment')
    report=f'''# R03 vs R12: archival audit (no retraining)\n\n- R12 jobs: {len(done)}; held-out prediction rows: {len(r12)}.\n- Both experiments cover {len(common)} shared participant identifiers, with {quality['label_disagreements']} diagnosis-label mismatches.\n- Corresponding repeat/seed/fold test sets are identical in **{quality['identical_r03_r12_splits']} of {len(keys)}** comparisons.\n- The two R12 arms share **{quality['identical_r12_arm_splits']} of {len(keys)}** matched fold test sets; matched participant observations: {len(paired)}.\n- Mean intersection size for corresponding 13-person test folds: {quality['mean_overlap_per_fold']:.2f} participants (range {quality['minimum_overlap_per_fold']}–{quality['maximum_overlap_per_fold']}).\n\n## Mean per-run metrics\n\n|Experiment|BAcc|AUROC|\n|---|---:|---:|\n|R03 primary|{d.loc['R03_primary','bacc']:.6f}|{d.loc['R03_primary','auroc']:.6f}|\n|R12 no shuffle|{d.loc['R12_none','bacc']:.6f}|{d.loc['R12_none','auroc']:.6f}|\n|R12 shuffle|{d.loc['R12_shuffle_on','bacc']:.6f}|{d.loc['R12_shuffle_on','auroc']:.6f}|\n\nR12 shuffle-minus-none BAcc: {(d.loc['R12_shuffle_on','bacc']-d.loc['R12_none','bacc']):.6f}. Reported paired bootstrap CI: {quality.get('reported_ci_diff_95','not supplied')}.\n\n## Interpretation\n\nR03 and R12 use different held-out fold assignments even when the repeat/fold/seed identifiers match. Their cross-experiment performance gap is **not** a controlled estimate of the effect of electrode shuffling. Within R12, the shuffle-versus-none contrast is matched on the same held-out participants and may be reported for its own experimental protocol.\n\nThis audit does not establish how much of the R03-vs-R12 gap is due to the fold assignment, data preprocessing, training settings or augmentation composition. Resolving each cause requires access to historical training specifications and potentially a harmonised rerun.\n'''
    (out/'R03_R12_TECHNICAL_REPORT.md').write_text(report,encoding='utf-8')
    print(report)
    return out

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--r12-raw',required=True,type=Path);ap.add_argument('--r12-report',required=True,type=Path);ap.add_argument('--r03',required=True,type=Path);ap.add_argument('--out',default='R12_AUDIT_OUTPUT');a=ap.parse_args();run(a.r12_raw,a.r12_report,a.r03, a.out)
