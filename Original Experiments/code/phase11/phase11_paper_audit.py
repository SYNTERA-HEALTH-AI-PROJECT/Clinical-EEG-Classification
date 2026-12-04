"""Phase 13: descriptive paper audit of real Phase 12 evidence, CPU-only.
Not a fresh test, no threshold optimization, no trained EEG model.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(fig, out, stem):
    fig.tight_layout()
    fig.savefig(out/(stem+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(out/(stem+'.svg'),bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--phase12',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.phase12) as z:
        assert z.testzip() is None, 'Corrupt Phase12 archive'
        subj=pd.read_csv(io.BytesIO(z.read('phase12_subject_sensitivity.csv')))
        info=json.loads(z.read('phase12_summary.json'))
        assert 'shift_control/phase12_mean_vs_shift_matched.csv' not in z.namelist(), 'Already has shift control: audit it separately'
    assert len(subj)==101 and subj.subject_id.nunique()==101 and set(subj.diagnosis)=={'HC','SZ'}
    assert subj.groupby('diagnosis').size().to_dict()=={'HC':50,'SZ':51}
    for k in ['low','middle','high','low_minus_high','mean_quality','retention_rate','low_high_channel_abs_rank_rho']:
        assert np.isfinite(subj[k]).all(),k
    assert np.allclose(subj.low-subj.high,subj.low_minus_high)
    assert info['n_qc_retained_windows']==54754 and info['channel_replacements']==5757
    g=subj.groupby(['diagnosis','sex']).agg(n=('subject_id','size'),mean_qc_score=('mean_quality','mean'),mean_retention=('retention_rate','mean'),mean_low_effect=('low','mean'),mean_middle_effect=('middle','mean'),mean_high_effect=('high','mean'),mean_low_minus_high=('low_minus_high','mean'),median_low_high_rank_rho=('low_high_channel_abs_rank_rho','median')).reset_index()
    g.to_csv(a.out/'P13_table_subgroups.csv',index=False)
    bydx=subj.groupby('diagnosis').agg(n=('subject_id','size'),mean_qc_score=('mean_quality','mean'),mean_retention=('retention_rate','mean'),mean_low_effect=('low','mean'),mean_high_effect=('high','mean'),mean_low_minus_high=('low_minus_high','mean')).reset_index()
    bydx.to_csv(a.out/'P13_table_diagnosis.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.1,4.6))
    pos={'HC':1,'SZ':2}
    for name in ['HC','SZ']:
        v=subj[subj.diagnosis.eq(name)].low_minus_high
        jitter=np.linspace(-.14,.14,len(v))
        ax.scatter(pos[name]+jitter,v,alpha=.72,s=19)
        ax.hlines(v.mean(),pos[name]-.23,pos[name]+.23,linewidth=2.3)
    ax.axhline(0,ls='--',lw=.9)
    ax.set(xticks=[1,2],xticklabels=['HC (n=50)','SZ (n=51)'],ylabel='Low-QC minus high-QC absolute probability response',title='Frozen EEG model input sensitivity, exploratory')
    save(fig,a.out,'P13_F01_subject_difference_by_diagnosis')
    fig,ax=plt.subplots(figsize=(7.2,4.5))
    for name in ['HC','SZ']:
        s=subj[subj.diagnosis.eq(name)]
        ax.scatter(s.mean_quality,s.low_minus_high,label=f'{name} (n={len(s)})',alpha=.75,s=22)
    ax.axhline(0,ls='--',lw=.9)
    ax.set(xlabel='Mean OOF audit-agreement score per subject',ylabel='Low-QC minus high-QC input sensitivity',title='Potential quality/diagnosis structure is descriptive')
    ax.legend();save(fig,a.out,'P13_F02_quality_sensitivity_diagnosis')
    fig,ax=plt.subplots(figsize=(7.2,4.5))
    for i,name in enumerate(['HC/F','HC/M','SZ/F','SZ/M']):
        d,s=name.split('/');v=subj[(subj.diagnosis==d)&(subj.sex==s)].retention_rate
        ax.scatter(np.full(len(v),i+1)+np.linspace(-.13,.13,len(v)),v,alpha=.7,s=18)
        ax.hlines(v.mean(),i+.8,i+1.2,linewidth=2.2)
    ax.set(xticks=[1,2,3,4],xticklabels=['HC/F','HC/M','SZ/F','SZ/M'],ylabel='Subject-level strict-QC retention',ylim=(0,1.04),title='Retention confounding: diagnosis and sex')
    save(fig,a.out,'P13_F03_subject_retention_by_group')
    assert not (a.out/'P13_F01_subject_difference_by_diagnosis.png').stat().st_size==0
    summary={'scope':'Already inspected ASEEG test evidence: exploratory descriptive audit, no independent evaluation',
             'n_subjects':101,'n_HC':50,'n_SZ':51,'n_perturbations':5757,
             'mean_low_minus_high':float(subj.low_minus_high.mean()),
             'median_subject_rank_agreement':float(subj.low_high_channel_abs_rank_rho.median()),
             'n_subjects_low_greater_high':int((subj.low>subj.high).sum()),
             'phase12_sha256':hashlib.sha256(a.phase12.read_bytes()).hexdigest(),
             'second_shift_run_present_in_upload':False,
             'limitations':['Previously inspected held-out cohort','QC means audit agreement, not clinical signal quality','Only 3 retained segments per person','Electrode montage not verified','Mean replacement may introduce out-of-distribution values']}
    (a.out/'P13_summary.json').write_text(json.dumps(summary,indent=2))
    tex=r'''% Descriptive supplement; no new independent confirmatory test.
\begin{table}[t]
\centering
\caption{Exploratory fixed-model channel-occlusion sensitivity by diagnosis. The three retained windows per person were selected at pre-specified audit-agreement quantiles. Values are mean absolute changes in the predicted-class probability after train-mean replacement of one indexed EEG channel.}
\label{tab:p13_diagnosis_sensitivity}
\begin{tabular}{lrrrr}
\hline
Group & People & Low QC & High QC & Low $-$ high \\
\hline
'''
    for r in bydx.itertuples(index=False):
        tex+=f'{r.diagnosis} & {r.n} & {r.mean_low_effect:.4f} & {r.mean_high_effect:.4f} & {r.mean_low_minus_high:.4f} ' + chr(92)*2 + '\n'
    tex+=r'''\hline
\end{tabular}
\end{table}
'''
    (a.out/'copy_inside_main_tex_phase13.tex').write_text(tex)
    print('PASS Phase13 descriptive audit: 101 participants, 50 HC/51 SZ; no training')
    print(bydx.to_string(index=False));print('Shift control absent from uploaded Phase12 zip; requires optional fixed-checkpoint inference')
if __name__=='__main__':main()
