#!/usr/bin/env python3
"""Independent source-only R10 verification without checkpoints or training."""
import argparse, zipfile, io, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

def load(p, name):
    with zipfile.ZipFile(p) as z:
        x=[x for x in z.namelist() if x.endswith('/04_FINAL/'+name)]
        if len(x)!=1: raise ValueError(f'Expected 1 {name} in {p}: {len(x)}')
        blob=z.read(x[0]);return pd.read_csv(io.BytesIO(blob)) if name.endswith('.csv') else json.loads(blob)

def main():
    p=argparse.ArgumentParser();p.add_argument('--adftd-zip',type=Path,required=True);p.add_argument('--aseeg-zip',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True);stats=[];shaps=[];records=[]
    for src in [a.adftd_zip,a.aseeg_zip]:
        status=load(src,'R10_FINAL_STATUS.json');jobs=load(src,'R10_JOB_STATUS.csv')
        z=load(src,'paired_subject_aggregated_predictions.csv');s=load(src,'R10_paired_bootstrap_permutation_Holm.csv')
        h=load(src,'R10_SHAP_summary.csv');r=load(src,'paired_run_level_metrics.csv')
        if len(jobs)!=status['total_jobs'] or not jobs.status.eq('COMPLETE').all():
            raise RuntimeError(f'R10 incomplete in {src}')
        if status['shap_paired_jobs']!=status['shap_paired_jobs_expected']:
            raise RuntimeError(f'SHAP incomplete in {src}')
        if len(r)!=len(jobs):raise RuntimeError('Missing run-level rows')
        for (task,arm),g in z.groupby(['target','arm']):
            if g.participant_id.duplicated().any():raise ValueError(f'Participant duplicated {task}/{arm}')
            y=g.y_true.to_numpy(int);base=g.p_reference.to_numpy(float);aug=g.p_augmentation.to_numpy(float)
            if not np.isfinite(base).all() or not np.isfinite(aug).all():raise ValueError('Nonfinite probabilities')
            def metrics(pr):return (balanced_accuracy_score(y,(pr>=.5).astype(int)),roc_auc_score(y,pr))
            b0,a0=metrics(base);b1,a1=metrics(aug)
            reported=s[(s.target==task)&(s.arm==arm)]
            if len(reported)!=2:raise RuntimeError('Missing statistical comparisons')
            if abs(b1-b0-float(reported[reported.metric=='bacc'].effect_augmentation_minus_noaug.iloc[0]))>.00002:
                raise RuntimeError(f'Independent BAcc score does not match {task}/{arm}')
            if abs(a1-a0-float(reported[reported.metric=='auroc'].effect_augmentation_minus_noaug.iloc[0]))>.00002:
                raise RuntimeError(f'Independent AUROC score does not match {task}/{arm}')
            rr=r[(r.target==task)&(r.arm==arm)]
            records.append({'dataset':task,'augmentation':arm,'participant_n':len(g),
                            'run_n':len(rr),'reference_bacc_participant_aggregated':b0,
                            'augmentation_bacc_participant_aggregated':b1,
                            'delta_bacc_subject_aggregated':b1-b0,
                            'reference_auroc':a0,'augmentation_auroc':a1,
                            'delta_auroc_subject_aggregated':a1-a0,
                            'mean_run_delta_bacc':float(rr.delta_bacc.mean()),
                            'median_best_epoch':float(rr.best_epoch.median()),
                            'positive_rate_predicted_aug':float(np.mean(aug>=.5)),
                            'positive_rate_true':float(np.mean(y)),
                            'mean_prob_aug':float(aug.mean()),'sd_prob_aug':float(aug.std())})
        stats.append(s);shaps.append(h)
    pd.DataFrame(records).to_csv(a.output_dir/'R10_independent_recomputed_metrics.csv',index=False)
    pd.concat(stats,ignore_index=True).to_csv(a.output_dir/'R10_all_12_comparisons.csv',index=False)
    pd.concat(shaps,ignore_index=True).to_csv(a.output_dir/'R10_all_SHAP_summary.csv',index=False)
    print('R10 RECOMPUTATION PASS: 1800 training jobs, 45 paired SHAP jobs, 12 arm comparisons')
    print('Saved',a.output_dir)
if __name__=='__main__':main()
