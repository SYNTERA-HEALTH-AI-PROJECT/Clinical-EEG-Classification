"""Paper-ready descriptive ADFTD cohort and preprocessing figures; no model result fabricated."""
import argparse,json
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from adftd_common import subjects_table,split_audit

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 raw=Path(a.raw);prep=Path(a.prepared);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 df=subjects_table(raw); split=pd.DataFrame(split_audit(df)); table=split.pivot_table(index='split',columns='Group',values='subject_id',aggfunc='count',fill_value=0).reindex(['train','val','test'])
 table=table.reindex(columns=['C','A']); table.columns=['HC','AD'];table.to_csv(out/'P15_binary_cohort_by_split.csv')
 fig,ax=plt.subplots(figsize=(6.5,4))
 table.plot.bar(ax=ax,rot=0);ax.set_ylabel('Number of subjects');ax.set_xlabel('Fixed subject-level role')
 ax.set_title('ADFTD: independently reconstructed author subject split');fig.tight_layout()
 fig.savefig(out/'P15_F01_ADFTD_split.png',dpi=300);fig.savefig(out/'P15_F01_ADFTD_split.svg');plt.close(fig)
 per=prep/'phase15_subject_preprocessing.csv'
 if not per.is_file():raise FileNotFoundError('Prepared data provenance missing')
 d=pd.read_csv(per)
 fig,ax=plt.subplots(figsize=(6.5,4)); d.boxplot(column='n_segments',by='Group',ax=ax,grid=False)
 ax.set_ylabel('Usable 1-second windows / subject');ax.set_xlabel('Group: A=AD, C=HC, F=FTD');fig.suptitle('');fig.tight_layout()
 fig.savefig(out/'P15_F02_ADFTD_window_counts.png',dpi=300);fig.savefig(out/'P15_F02_ADFTD_window_counts.svg');plt.close(fig)
 summ=d.groupby('Group').agg(subjects=('subject_id','nunique'),segments=('n_segments','sum'),median_windows=('n_segments','median'),nonfinite_rejected=('n_nonfinite_rejected','sum')).reset_index()
 summ.to_csv(out/'P15_ADFTD_preprocessing_by_group.csv',index=False)
 latex=r'''\begin{table}[t]
\centering
\caption{ADFTD binary cohort using the author-specified disjoint subject identities. Recordings were reconstructed from the public preprocessed derivatives; the unavailable author-formatted crops are not claimed reproduced.}
\label{tab:adftd_subject_cohort}
\begin{tabular}{lrrr}\hline
Split & HC & AD & Total \\\hline
'''
 for role,row in table.iterrows():latex+=f'{role.capitalize()} & {row.HC} & {row.AD} & {row.HC+row.AD} '+r'\\'+'\n'
 latex+=r'\hline\end{tabular}\end{table}'+'\n'
 (out/'copy_inside_main_tex_ADFTD_cohort.tex').write_text(latex,encoding='utf8')
 print('Figures + CSV + LaTeX written to',out)
if __name__=='__main__':main()
