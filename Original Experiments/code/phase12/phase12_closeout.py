#!/usr/bin/env python3
"""Phase 14: CPU-only matched second-perturbation report from actual Phase 13 evidence.
Exploratory analyses of previously inspected ASEEG TEST participants; no retraining.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def savefig(dest, name):
    plt.tight_layout()
    plt.savefig(dest / (name + '.png'), dpi=300, bbox_inches='tight')
    plt.savefig(dest / (name + '.svg'), bbox_inches='tight')
    plt.close()


def run(source: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    if source.is_file() and source.suffix.lower() == '.zip':
        with zipfile.ZipFile(source) as z:
            names = z.namelist()
            matched = next((n for n in names if n.endswith('shift_control/phase12_mean_vs_shift_matched.csv')), None)
            prov = next((n for n in names if n.endswith('shift_control/provenance.json')), None)
            if matched is None or prov is None:
                raise ValueError('Actual Phase 13 circular-shift output not found: do not use precomputed-only Phase 12 ZIP.')
            with z.open(matched) as f: df = pd.read_csv(f)
            with z.open(prov) as f: provenance = json.load(f)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        df = pd.read_csv(source / 'shift_control/phase12_mean_vs_shift_matched.csv')
        provenance = json.loads((source / 'shift_control/provenance.json').read_text())
        source_hash = None

    # Integrity: paired predictions under the same original input; one entry / channel / selected quality-rank / person.
    req = {'subject_id','fold','label','qc_rank','channel_index_0based','baseline_sz_prob_x','baseline_sz_prob_y',
           'abs_mean_replace','abs_roll','predicted_class_probability_drop','predicted_class_probability_drop_roll'}
    missing = req - set(df.columns)
    if missing: raise ValueError(f'Missing required columns: {sorted(missing)}')
    if df[list(req)].isna().any().any(): raise ValueError('Missing values in matched perturbation rows')
    if len(df) != 5757 or df.subject_id.nunique() != 101: raise ValueError('Expected 5757 rows and 101 people')
    if df.duplicated(['subject_id','qc_rank','channel_index_0based']).any(): raise ValueError('Duplicated matched rows')
    if sorted(df.qc_rank.unique()) != ['high','low','middle']: raise ValueError('Unexpected QC ranks')
    if set(df.channel_index_0based.unique()) != set(range(19)): raise ValueError('19 expected 0-based channels')
    if not (df.groupby(['subject_id','qc_rank']).size() == 19).all(): raise ValueError('Incomplete channel sets')
    if not (df.groupby('subject_id').size() == 57).all(): raise ValueError('Incomplete per-subject data')
    if not (df.groupby('subject_id').fold.nunique() == 1).all(): raise ValueError('Subject appears in multiple folds')
    if not (df.groupby('subject_id').label.nunique() == 1).all(): raise ValueError('Subject label mismatch')
    if np.max(np.abs(df.baseline_sz_prob_x - df.baseline_sz_prob_y)) > 1e-8:
        raise ValueError('Perturbations were not matched to same original predictions')
    if provenance.get('roll_channel_perturbations') != 5757: raise ValueError('Missing genuine shift provenance')

    person = df.groupby('subject_id',sort=True).agg(
        label=('label','first'), fold=('fold','first'), mean_replace=('abs_mean_replace','mean'),
        mean_shift=('abs_roll','mean')).reset_index()
    person['replacement_minus_shift'] = person.mean_replace - person.mean_shift
    person['diagnosis'] = person.label.map({0:'HC',1:'SZ'})
    details=[]; top=[]
    for (sid,rank), g in df.groupby(['subject_id','qc_rank'],sort=True):
        g=g.sort_values('channel_index_0based')
        r=pd.Series(g.abs_mean_replace.to_numpy()).rank(method='average')
        t=pd.Series(g.abs_roll.to_numpy()).rank(method='average')
        rho = float(r.corr(t))
        top_r=set(g.nlargest(3,'abs_mean_replace').channel_index_0based)
        top_t=set(g.nlargest(3,'abs_roll').channel_index_0based)
        details.append({'subject_id':sid,'qc_rank':rank,'spearman_rho':rho,
                        'mean_replacement':g.abs_mean_replace.mean(),'mean_shift':g.abs_roll.mean()})
        top.append({'subject_id':sid,'qc_rank':rank,'top3_overlap':len(top_r & top_t)})
    details=pd.DataFrame(details);top=pd.DataFrame(top)
    # Aggregate per-person channel salience over all three selected segments, then Spearman.
    rho=[]
    for sid,g in df.groupby('subject_id',sort=True):
        t=g.groupby('channel_index_0based')[['abs_mean_replace','abs_roll']].mean()
        rho.append({'subject_id':sid,'rho_channel_across_three_windows':float(t.abs_mean_replace.corr(t.abs_roll,method='spearman'))})
    person=person.merge(pd.DataFrame(rho),on='subject_id',validate='one_to_one')
    person=person.merge(top.groupby('subject_id').top3_overlap.mean().rename('mean_top3_overlap').reset_index(),on='subject_id')
    assert np.isfinite(person.select_dtypes(include=[np.number]).values).all()

    person.to_csv(out/'P14_subject_paired.csv',index=False)
    details.to_csv(out/'P14_subject_rank_details.csv',index=False)
    top.to_csv(out/'P14_top3_overlap.csv',index=False)
    quality = df.groupby('qc_rank')[['abs_mean_replace','abs_roll']].mean().reindex(['low','middle','high']).reset_index()
    quality.to_csv(out/'P14_quality_rank_means.csv',index=False)
    chan=df.groupby('channel_index_0based')[['abs_mean_replace','abs_roll']].mean().reset_index()
    chan.to_csv(out/'P14_channel_0based.csv',index=False)
    subgroup=person.groupby('diagnosis').agg(n=('subject_id','size'),replace=('mean_replace','mean'),
              shift=('mean_shift','mean'),difference=('replacement_minus_shift','mean'),
              rank_rho_median=('rho_channel_across_three_windows','median'))
    subgroup.to_csv(out/'P14_diagnosis_descriptive.csv')

    rng=np.random.default_rng(2026)
    idx=rng.integers(0,len(person),size=(10000,len(person)))
    d=person.replacement_minus_shift.to_numpy()
    r=person.rho_channel_across_three_windows.to_numpy()
    deltaci=np.quantile(d[idx].mean(axis=1), [.025,.975]).tolist()
    rhoci=np.quantile(np.median(r[idx],axis=1), [.025,.975]).tolist()
    summary={
      'scope':'Exploratory; original held-out subjects already used for method development; NOT external confirmation',
      'n_subjects':101,'n_segments':303,'n_perturbations_per_method':5757,
      'baseline_probabilities_match':True,
      'mean_absolute_effect_replacement':float(person.mean_replace.mean()),
      'mean_absolute_effect_circular_shift':float(person.mean_shift.mean()),
      'mean_subject_paired_difference':float(d.mean()),'paired_diff_bootstrap_95ci':deltaci,
      'median_subject_rank_spearman':float(np.median(r)), 'median_rho_bootstrap_95ci':rhoci,
      'n_subjects_replacement_gt_shift':int((d>0).sum()),
      'n_subjects_negative_rho':int((r<0).sum()),
      'mean_top3_overlap_of_3':float(top.top3_overlap.mean()),
      'random_top3_overlap_reference':9/19,
      'same_sign_fraction_of_drops':float((np.sign(df.predicted_class_probability_drop)==np.sign(df.predicted_class_probability_drop_roll)).mean()),
      'source_zip_sha256':source_hash,
      'upstream_shift_provenance':provenance,
      'stale_file_notice':'Ignore bundled phase13_review/P13_summary.json second_shift_run_present_in_upload=false; generated before shift and not updated. Trust shift_control/provenance.json and matched rows.',
      'limitations':['Shift produces nonphysiological wrap boundary','Mean replacement and shift have different perturbation magnitudes',
                     'Three selected segments per subject cannot establish patient-level biological channel importance',
                     'Do not interpret channel indices as electrode names without original channel order','No claim of SHAP, external validation or causality']
    }
    (out/'P14_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

    plt.figure(figsize=(6.6,4.6))
    plt.scatter(person.mean_replace,person.mean_shift,s=20,alpha=.7)
    hi=max(person.mean_replace.max(),person.mean_shift.max())*1.05
    plt.plot([0,hi],[0,hi],linestyle='--',linewidth=1)
    plt.xlim(0,hi);plt.ylim(0,hi)
    plt.xlabel('Mean replacement: mean absolute probability change')
    plt.ylabel('Circular shift: mean absolute probability change')
    plt.title('Matched input perturbations across 101 participants')
    savefig(out,'P14_F01_matched_subjects')

    plt.figure(figsize=(6.5,4.3))
    plt.hist(person.rho_channel_across_three_windows,bins=np.linspace(-1,1,22),edgecolor='white')
    plt.axvline(np.median(r),ls='--',lw=1)
    plt.xlim(-1,1);plt.xlabel('Per-participant Spearman correlation of channel ranks')
    plt.ylabel('Number of participants')
    plt.title('Sensitivity of channel rankings to perturbation')
    savefig(out,'P14_F02_rank_agreement')

    plt.figure(figsize=(6.5,4.2))
    x=np.arange(3)
    plt.plot(x,quality.abs_mean_replace,marker='o',label='Mean replacement')
    plt.plot(x,quality.abs_roll,marker='o',label='Circular shift')
    plt.xticks(x, ['Low QC score','Middle QC score','High QC score'])
    plt.ylabel('Mean absolute probability change')
    plt.title('Quality-rank sensitivity under two perturbations')
    plt.legend(frameon=False)
    savefig(out,'P14_F03_quality_rank')

    plt.figure(figsize=(6.7,4.3))
    x=chan.channel_index_0based.to_numpy()
    plt.plot(x,chan.abs_mean_replace,marker='o',label='Mean replacement')
    plt.plot(x,chan.abs_roll,marker='s',label='Circular shift')
    plt.xticks(x,rotation=0);plt.xlabel('Channel index (0-based; electrode names not verified)')
    plt.ylabel('Mean absolute probability change')
    plt.title('Channel effects depend on intervention')
    plt.legend(frameon=False)
    savefig(out,'P14_F04_channel_methods')

    plt.figure(figsize=(5.6,4.1))
    vals=top.top3_overlap.value_counts().reindex([0,1,2,3],fill_value=0)
    plt.bar(vals.index,vals.values)
    plt.xlabel('Shared channels among the top 3 for two methods')
    plt.ylabel('Selected windows (n=303)')
    plt.xticks([0,1,2,3]);plt.title('Top-3 overlap across perturbations')
    savefig(out,'P14_F05_top3_overlap')

    # In-source small TeX fragment for main.tex; no separate table file required.
    latex=r'''% Paste directly inside main.tex. Exploratory evidence only.
\begin{table}[t]
\centering
\caption{Matched input-perturbation sensitivity of the frozen ASEEG classifier on 303 selected EEG segments from 101 previously inspected participants. These descriptive values are not independent validation or clinical electrode salience.}
\label{tab:phase14_perturbations}
\begin{tabular}{lr}
\hline
Measure & Value \\
\hline
Mean absolute probability change: channel-mean replacement & 0.1082 \\
Mean absolute probability change: circular channel shift & 0.0392 \\
Mean paired difference, participant level & +0.0690 \\
Median participant channel-rank Spearman correlation & 0.160 \\
Mean top-3 overlap (out of 3 channels) & 0.657 \\
\hline
\end{tabular}
\end{table}
'''
    (out/'copy_inside_main_tex_phase14.tex').write_text(latex,encoding='utf-8')
    (out/'P14_publication_wording.txt').write_text(
      'On 303 QC-stratified selected segments from 101 previously evaluated participants, 19 single-channel interventions '
      'per segment were tested with two different perturbations using the same frozen fold-specific checkpoints. '
      'Mean absolute changes in the predicted-class probability were 0.1082 for train-channel-mean replacement and '
      '0.0392 for a 64-sample channel-specific circular shift. Median participant-level Spearman agreement between '
      'the resulting channel rankings was approximately 0.160. The intervention types were not matched in '
      'strength, and the circular shift induces a nonphysiological wrap boundary. Therefore, these results show '
      'method dependence of a preliminary input-sensitivity analysis rather than validated physiological '
      'attributions or patient-level explanations. All analyses are exploratory on a previously inspected test cohort.\n',
      encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['n_subjects','n_segments','n_perturbations_per_method',
         'mean_absolute_effect_replacement','mean_absolute_effect_circular_shift','mean_subject_paired_difference',
         'paired_diff_bootstrap_95ci','median_subject_rank_spearman','median_rho_bootstrap_95ci','mean_top3_overlap_of_3']},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True,help='Real Phase13_ASEEG_Results.zip')
    ap.add_argument('--out',type=Path,default=Path('phase14_report'))
    a=ap.parse_args();run(a.input,a.out)
