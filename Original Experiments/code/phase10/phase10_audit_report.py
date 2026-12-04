"""Exploratory, no-training audit of original Phase 11 actual evidence.
Output is descriptive; patients (not EEG segments) are the resampling unit.
"""
import argparse, io, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def store(fig, output, stem):
    fig.tight_layout()
    fig.savefig(output / (stem+'.png'), dpi=300, bbox_inches='tight')
    fig.savefig(output / (stem+'.svg'), bbox_inches='tight')
    plt.close(fig)

def bootstrap(x, seed=2026, repeats=2000):
    x=np.asarray(x,dtype=float)
    if not (len(x)==101 and np.isfinite(x).all()):
        raise ValueError('Invalid subject-paired bootstrap input')
    rng=np.random.default_rng(seed)
    vals=x[rng.integers(0,len(x),(repeats,len(x)))].mean(axis=1)
    return np.percentile(vals,[2.5,97.5]).tolist()

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--phase11',required=True)
    a.add_argument('--out',required=True)
    args=a.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.phase11) as z:
        if z.testzip() is not None:raise ValueError('Broken submitted Phase11 ZIP')
        def data(p):return pd.read_csv(io.BytesIO(z.read(p)))
        sub=data('phase11B_segment_audit/phase11_subject_deletion.csv')
        deletion=data('phase11B_segment_audit/phase11_deletion_metrics.csv')
        seg=data('phase11B_segment_audit/phase11_segment_exact_uniform_influence.csv')
        ch=data('phase11C_channel_pilot/phase11_channel_occlusion.csv')
        meta=json.loads(z.read('phase11C_channel_pilot/provenance.json'))
        decision=json.loads(z.read('phase11A_report/phase11_phase10_decision.json'))
    if not (len(sub)==101 and sub.subject_id.is_unique and sub.n_windows.sum()==54754 and
            sorted(sub.fold.unique().tolist())==[1,2,3,4,5] and sub.label.sum()==51):
        raise ValueError('Subject/deletion audit not complete')
    if len(seg)!=54754 or seg.duplicated(['subject_id','npz_index','start_sample']).any():
        raise ValueError('Incomplete per-window audit')
    if (len(ch)!=5757 or ch.subject_id.nunique()!=101 or
        ch.duplicated(['subject_id','qc_rank','channel_index_0based']).any() or
        ch.groupby(['subject_id','qc_rank']).size().ne(19).any() or
        sorted(ch.qc_rank.unique().tolist())!=['high','low','middle'] or
        sorted(ch.channel_index_0based.unique().tolist())!=list(range(19))):
        raise ValueError('Invalid actual channel pilot')
    if not (meta['n_people']==101 and meta['forward_perturbations']==5757 and
            decision['all_folds_choose_uniform'] and decision['difference_in_prediction_max_abs']==0):
        raise ValueError('Evidence provenance mismatch')
    if ch[['baseline_sz_prob','heldout_qc_proxy','label','npz_index','start_sample','fold']].isna().any().any():
        raise ValueError('Incomplete channel pilot values')
    gp=ch.groupby(['subject_id','qc_rank'])
    if gp.baseline_sz_prob.agg(lambda s:s.max()-s.min()).max()>1e-6:
        raise ValueError('Channel-pilot original baseline changes across channels')
    if gp.heldout_qc_proxy.agg(lambda s:s.max()-s.min()).max()>1e-6:
        raise ValueError('Channel-pilot QC score changes across channels')
    temp=ch.assign(abs_drop=ch.predicted_class_probability_drop.abs())
    ss=temp.groupby(['subject_id','qc_rank']).agg(abs_change=('abs_drop','mean'),signed_change=('predicted_class_probability_drop','mean'),quality=('heldout_qc_proxy','first'),label=('label','first'),fold=('fold','first')).reset_index()
    wide=ss.pivot(index='subject_id',columns='qc_rank',values='abs_change')
    if not len(wide)==101:raise ValueError('No complete subject pairs')
    delta=wide['low']-wide['high']; ci=bootstrap(delta.to_numpy())
    subj=wide.copy();subj['low_minus_high']=delta
    subj=subj.join(sub.set_index('subject_id')[['label','diagnosis','sex','mean_quality','retention_rate','quality_support_spearman','conf_delta_low_q','conf_delta_high_support','conf_delta_random']])
    rank=[]
    for sid,g in temp.groupby('subject_id'):
        pv=g.pivot(index='channel_index_0based',columns='qc_rank',values='abs_drop')
        rho=spearmanr(pv['low'],pv['high']).statistic
        rank.append((sid,rho))
    rank=pd.DataFrame(rank,columns=['subject_id','low_high_channel_abs_rank_rho']).set_index('subject_id')
    subj=subj.join(rank);subj.to_csv(out/'phase12_subject_sensitivity.csv')
    channel=temp.groupby(['subject_id','channel_index_0based']).abs_drop.mean().reset_index()
    channel=channel.groupby('channel_index_0based').abs_drop.agg(['mean','std','count']).reset_index()
    channel.to_csv(out/'phase12_channel_absolute_summary.csv',index=False)
    summary={'scope':'EXPLORATORY secondary analysis of previously inspected ASEEG TEST evidence',
        'n_subjects':101,'n_qc_retained_windows':54754,'channel_pilot_selected_segments':303,'channel_replacements':5757,
        'mean_abs_effect_by_quality':wide.mean().to_dict(),'low_minus_high_abs_effect_mean':float(delta.mean()),'low_minus_high_95pct_subject_bootstrap':ci,
        'median_subject_channel_rank_spearman_low_vs_high':float(rank.low_high_channel_abs_rank_rho.median()),
        'mean_subject_qc_vs_predicted_class_support_spearman':float(sub.quality_support_spearman.mean()),
        'low_qc_deletion_mean_predicted_class_confidence_delta':float(sub.conf_delta_low_q.mean()),
        'random_deletion_mean_predicted_class_confidence_delta':float(sub.conf_delta_random.mean()),
        'baseline_n_correct':int(((sub.baseline>=.5).astype(int)==sub.label).sum()),
        'lowest_qc_deletion_n_correct':int(((sub.remove_low_quality>=.5).astype(int)==sub.label).sum()),
        'no_quality_pooling_gain':bool(decision['all_folds_choose_uniform']),
        'source_phase11_sha256':hashlib.sha256(Path(args.phase11).read_bytes()).hexdigest(),
        'source_channel_pilot':meta,
        'limits':['Not SHAP','Input mean replacement is out-of-distribution sensitive','Only three retained windows per patient','Channels are original indexes without verified EEG montage','Subject tests already viewed; no new confirmatory claims']}
    (out/'phase12_summary.json').write_text(json.dumps(summary,indent=2))
    # One separate plot per scientific question. Names are stable across runs.
    fig,ax=plt.subplots(figsize=(6.6,5))
    ax.scatter(wide['low'],wide['high'],alpha=.55,s=24)
    ax.plot([0,.65],[0,.65],linestyle='--')
    ax.set(xlabel='Low-QC retained window: mean absolute channel effect',ylabel='High-QC retained window: mean absolute channel effect',title='Paired frozen-model channel sensitivity (101 subjects)');store(fig,out,'P12_F01_paired_channel_sensitivity')
    fig,ax=plt.subplots(figsize=(7,4.3))
    ax.hist(rank.low_high_channel_abs_rank_rho,bins=17)
    ax.axvline(0,linestyle='--');ax.set(xlabel='Spearman rho: absolute channel effects, low vs high QC',ylabel='Participants',title='Within-person channel-sensitivity rank agreement');store(fig,out,'P12_F02_rank_stability')
    fig,ax=plt.subplots(figsize=(8,4.2));ax.bar(channel.channel_index_0based,channel['mean'])
    ax.set(xticks=list(range(19)),xlabel='Original channel index (0-based; no montage assumed)',ylabel='Mean absolute model-probability change',title='Frozen input-mean replacement: descriptive channel summary');store(fig,out,'P12_F03_channel_absolute_effect')
    fig,ax=plt.subplots(figsize=(7,4.2));ax.scatter(sub.mean_quality,sub.quality_support_spearman,alpha=.65)
    ax.axhline(0,linestyle='--');ax.set(xlabel='Participant mean held-out QC proxy',ylabel='QC vs predicted-class support: within-person rho',title='Quality agreement is not equivalent to diagnostic evidence');store(fig,out,'P12_F04_qc_vs_support')
    fig,ax=plt.subplots(figsize=(7.5,4.1))
    vals=[sub.conf_delta_low_q,sub.conf_delta_high_support,sub.conf_delta_random]
    ax.boxplot(vals,tick_labels=['Remove lowest 10% QC','Remove top 10% support','Random 10% (mean)'],showfliers=False)
    ax.axhline(0,linestyle='--');ax.set(ylabel='Change in original predicted-class confidence',title='Patient-level segment-deletion control');store(fig,out,'P12_F05_deletion_confidence')
    fig,ax=plt.subplots(figsize=(7,4.2))
    chart=[subj[(subj.diagnosis==d)]['low_minus_high'] for d in ['HC','SZ']]
    ax.boxplot(chart,tick_labels=['HC (n=50)','SZ (n=51)'],showfliers=False)
    ax.axhline(0,linestyle='--');ax.set(ylabel='Low minus high QC: mean absolute occlusion effect',title='Descriptive diagnostic-group check');store(fig,out,'P12_F06_diagnosis_sensitivity')
    # Directly pasteable into the manuscript main.tex, but not a new independent result.
    def pct(x):return f'{100*x:.2f}'
    # safer explicit LaTex rewrite, preserving row double slashes.
    lines=[
      '% Descriptive pilot; previously inspected ASEEG cohort. Insert into main.tex.',
      r'\begin{table}[t]',r'\centering',
      r"\caption{Exploratory frozen-model mean-replacement pilot using three Strict-QC windows per individual (101 people). Values average absolute model-predicted class probability changes over the 19 indexed channels, then over people. The QC value is an audit-agreement proxy, not a clinical quality score.}",
      r'\label{tab:phase12_channel_pilot}',r'\begin{tabular}{lr}',r'\hline',
      r'Selected retained-window QC rank & Mean absolute change \\',r'\hline']
    for nam in ['low','middle','high']:lines.append(f'{nam.capitalize()} & {wide[nam].mean():.4f} '+r'\\')
    lines.extend([r'\hline',r'\end{tabular}',r'\end{table}'])
    (out/'copy_inside_main_tex_phase12.tex').write_text('\n'.join(lines)+'\n')
    print('PASS actual submitted Phase11 results: 101 participants, 54,754 strict-QC windows, 303 pilot segments, 5,757 channel perturbations')
    print('Abs channel effect low/middle/high:',{k:round(float(wide[k].mean()),5) for k in ['low','middle','high']})
    print('Paired low-high mean delta:',round(float(delta.mean()),5),'bootstrap95',list(map(lambda x:round(x,5),ci)))
    print('Median per-subject low/high channel rank rho:',round(float(rank.low_high_channel_abs_rank_rho.median()),4))
    print('QC deletion correct:',summary['baseline_n_correct'],'->',summary['lowest_qc_deletion_n_correct'])
    print('Wrote 6 figures at 300 DPI plus SVG and manuscript table, no GPU')
if __name__=='__main__':main()
