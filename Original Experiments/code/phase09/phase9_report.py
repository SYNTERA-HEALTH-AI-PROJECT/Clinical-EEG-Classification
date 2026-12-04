"""Immediate manuscript audit of Phase10 results: NO training, NO hypothesis mining.
Reads only the original uploaded result ZIP; stops on corrupt/inconsistent records.
"""
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def readcsv(z,n): return pd.read_csv(io.BytesIO(z.read(n)))
def plot(fig, out, basename):
    fig.tight_layout(); fig.savefig(out/(basename+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(basename+'.svg'),bbox_inches='tight');plt.close(fig)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--phase10',required=True);p.add_argument('--out',required=True); a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.phase10) as z:
        if z.testzip() is not None: raise ValueError('Bad source ZIP CRC')
        oo=readcsv(z,'phase10_OOF_subject_predictions.csv'); vv=readcsv(z,'validation_alpha_grid.csv'); aa=readcsv(z,'fold_selected_alpha.csv'); mm=readcsv(z,'protocol_metrics.csv'); pr=json.loads(z.read('provenance.json'))
    assert len(oo)==101 and oo.subject_id.is_unique and oo.label.sum()==51 and oo.n_windows.sum()==54754 and set(oo.fold)==set(range(1,6))
    assert len(aa)==5 and len(vv)==20 and len(mm)>=3
    for r in aa.itertuples(index=False):
        g=vv[vv.fold.eq(r.fold)].sort_values(['balanced_accuracy','alpha'],ascending=[False,True]);assert float(g.iloc[0].alpha)==float(r.selected_alpha)
    all_zero=(aa.selected_alpha==0).all()
    if all_zero:
        assert (oo.mean_probability-oo.quality_weighted_probability).abs().max()<1e-12
        assert np.allclose(mm[mm.method.str.startswith('shuffled_quality')].accuracy, mm[mm.method.eq('mean_probability')].iloc[0].accuracy)
    summary={'n_subjects':int(len(oo)),'test_windows':int(oo.n_windows.sum()),'selected_alpha':aa.set_index('fold').selected_alpha.to_dict(),'all_folds_choose_uniform':bool(all_zero),'difference_in_prediction_max_abs':float((oo.mean_probability-oo.quality_weighted_probability).abs().max()),'interpretation':'Exploratory negative quality-weighting ablation; sham degenerates to uniform because alpha=0. No positive XAI claim.'}
    (out/'phase11_phase10_decision.json').write_text(json.dumps(summary,indent=2))
    vv.to_csv(out/'phase11_validation_grid.csv',index=False)
    mm[mm.method.isin(['mean_probability','majority_voting','quality_weighted'])].to_csv(out/'phase11_core_metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.4,4.2))
    for f,g in vv.groupby('fold'):
        ax.plot(g.alpha,g.balanced_accuracy*100,marker='o',label=f'Fold {f}')
    ax.set(xlabel='QC weighting exponent (alpha)',ylabel='Validation balanced accuracy (%)',title='Validation selection: frozen subject-level pooling');ax.legend(ncol=3,fontsize=8)
    plot(fig,out,'P11_F01_validation_alpha')
    fig,ax=plt.subplots(figsize=(7.6,4))
    b=mm[mm.method.isin(['mean_probability','majority_voting','quality_weighted'])].copy()
    ax.bar(b.method.str.replace('_',' ',regex=False),b.accuracy*100)
    ax.set(ylabel='OOF subject-level accuracy (%)',ylim=(0,100),title='No gain from validation-selected QC weighting');ax.tick_params(axis='x',rotation=12)
    plot(fig,out,'P11_F02_phase10_accuracy')
    tab='''% Descriptive exploratory Phase 10 result. Insert in main.tex, not a confirmatory claim.
\\begin{table}[t]
\\centering
\\caption{Subject-level pooling of frozen strict-QC MTDNet outputs on ASEEG (101 individuals; five unchanged folds). All validation folds selected $\\alpha=0$, so quality-weighted and uniform pooling are identical.}
\\label{tab:phase10_negative_result}
\\begin{tabular}{lrrrr}
\\hline
Method & Accuracy (\\%) & Balanced accuracy (\\%) & Macro-F1 (\\%) & AUROC \\\\
\\hline
'''
    for method,lab in [('mean_probability','Uniform mean'),('majority_voting','Majority voting'),('quality_weighted','Validation-selected QC weight')]:
        x=mm[mm.method==method].iloc[0]
        tab+=f"{lab} & {x.accuracy*100:.2f} & {x.balanced_accuracy*100:.2f} & {x.macro_f1*100:.2f} & {x.auroc:.4f} " + r" \\" + "\n"
    tab+='\\hline\n\\end{tabular}\n\\end{table}\n'
    (out/'copy_inside_main_tex_phase10_negative_result.tex').write_text(tab)
    (out/'interpretation.txt').write_text('All five validation folds chose alpha 0. The quality-weighted test arm is exactly the uniform mean. Shuffled controls cannot assess alignment at alpha 0. This is a negative, development-set-exploratory result, not statistical proof that signal quality never matters.\n')
    print('PASS: 101 subjects, 54,754 test windows, five folds; selected alpha=',list(aa.selected_alpha),'all probabilities equal=',all_zero)
if __name__=='__main__':main()
