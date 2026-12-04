import argparse,json,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score,confusion_matrix,roc_curve

def M(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float);pr=(p>=.5).astype(int)
    return {'accuracy':accuracy_score(y,pr),'balanced_accuracy':balanced_accuracy_score(y,pr),'macro_f1':f1_score(y,pr,average='macro',zero_division=0),'auroc':roc_auc_score(y,p),'confusion':confusion_matrix(y,pr,labels=[0,1]).tolist()}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase15',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];preds=[];hist=[];reports=[]
    for d in sorted(a.root.glob('seed*')):
        if not (d/'seed_report.json').is_file(): continue
        r=json.loads((d/'seed_report.json').read_text());reports.append(r)
        seed=r['seed']
        h=pd.read_csv(d/'training_history.csv');hist.append(h)
        for rule in ['last','best_subject_val']:
            q=pd.read_csv(d/f'test_subject_predictions_{rule}.csv');preds.append(q)
            for agg,col in [('mean','p_ad'),('majority','majority_p_ad')]:
                mm=M(q.y_true,q[col]);rows.append({'seed':seed,'checkpoint_rule':rule,'aggregation':agg,**{k:v for k,v in mm.items() if k!='confusion'}})
    if not rows: raise RuntimeError('no complete seed results')
    met=pd.DataFrame(rows);allp=pd.concat(preds,ignore_index=True);allh=pd.concat(hist,ignore_index=True)
    met.to_csv(a.out/'P16_seed_metrics.csv',index=False);allp.to_csv(a.out/'P16_subject_predictions_all_seeds.csv',index=False);allh.to_csv(a.out/'P16_training_history_all_seeds.csv',index=False)
    summary=[]
    for (rule,agg),g in met.groupby(['checkpoint_rule','aggregation']):
        x={'checkpoint_rule':rule,'aggregation':agg,'n_seeds':len(g)}
        for c in ['accuracy','balanced_accuracy','macro_f1','auroc']:
            x[c+'_mean']=g[c].mean();x[c+'_sd']=g[c].std(ddof=1) if len(g)>1 else 0.
        summary.append(x)
    sm=pd.DataFrame(summary);sm.to_csv(a.out/'P16_summary_metrics.csv',index=False)
    # ensemble across seeds, primary LAST only
    q=allp[allp.checkpoint_rule=='last'].groupby('subject_id',sort=True).agg(y_true=('y_true','first'),p_ad=('p_ad','mean'),majority_p_ad=('majority_p_ad','mean')).reset_index()
    ens_mean=M(q.y_true,q.p_ad);ens_maj=M(q.y_true,q.majority_p_ad)
    q.to_csv(a.out/'P16_LAST_ensemble_subject_predictions.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    # seed performance
    fig,ax=plt.subplots(figsize=(7,4.5))
    g=met[(met.checkpoint_rule=='last') & (met.aggregation=='mean')]
    ax.bar(g.seed.astype(str),100*g.accuracy);ax.set_ylim(0,100);ax.set_xlabel('Seed');ax.set_ylabel('Subject accuracy (%)');ax.set_title('ADFTD independent reconstruction: LAST checkpoint');fig.tight_layout()
    fig.savefig(a.out/'P16_F01_seed_accuracy.png',dpi=300);fig.savefig(a.out/'P16_F01_seed_accuracy.svg');plt.close(fig)
    # ensemble ROC
    fig,ax=plt.subplots(figsize=(5.6,4.4));fpr,tpr,_=roc_curve(q.y_true,q.p_ad);ax.plot(fpr,tpr,label=f'AUC={ens_mean["auroc"]:.3f}');ax.plot([0,1],[0,1],linestyle='--');ax.set_xlabel('False-positive rate');ax.set_ylabel('True-positive rate');ax.legend();fig.tight_layout();fig.savefig(a.out/'P16_F02_LAST_ensemble_ROC.png',dpi=300);fig.savefig(a.out/'P16_F02_LAST_ensemble_ROC.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.6,4.4));ConfusionMatrixDisplay(np.array(ens_mean['confusion']),display_labels=['HC','AD']).plot(ax=ax,cmap='Blues',colorbar=False);fig.tight_layout();fig.savefig(a.out/'P16_F03_LAST_ensemble_confusion.png',dpi=300);fig.savefig(a.out/'P16_F03_LAST_ensemble_confusion.svg');plt.close(fig)
    # validation trajectory by seed
    fig,ax=plt.subplots(figsize=(7,4.5))
    for seed,g in allh.groupby('seed'): ax.plot(g.epoch,100*g.val_subject_macro_f1,label=str(seed))
    ax.set_xlabel('Epoch');ax.set_ylabel('Validation subject Macro-F1 (%)');ax.legend(title='Seed',ncol=3);fig.tight_layout();fig.savefig(a.out/'P16_F04_validation_trajectory.png',dpi=300);fig.savefig(a.out/'P16_F04_validation_trajectory.svg');plt.close(fig)
    # phase15 comparison if present
    p15=None
    if a.phase15 and a.phase15.exists():
        import zipfile,io
        with zipfile.ZipFile(a.phase15) as z: p15=json.loads(z.read('P15_AD_metrics.json'))
    final={'status':'COMPLETE_PHASE16_REPORT','seed_summary':summary,'last_ensemble_mean':ens_mean,'last_ensemble_majority':ens_maj,'phase15_seed41_fast':p15,'limitations':['Public derivative reconstruction is not bit-identical to unavailable author crops','Official single_fold.py monitors test each epoch and reports LAST checkpoint; Phase16 keeps test sealed until training ends','Five-seed variance reflects optimization seed on one fixed subject split, not resampling of subjects']}
    (a.out/'P16_summary.json').write_text(json.dumps(final,indent=2),encoding='utf8')
    # LaTeX
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{AD/HC performance on the fixed ADFTD held-out subjects using an independent reconstruction of the public derivatives. Training uses the official MTDNet architecture, author-style augmentation, and five seeds; the test set remains sealed during training.}',r'\label{tab:p16_adftd}',r'\begin{tabular}{llrrrr}',r'\hline',r'Checkpoint & Aggregation & Accuracy (\%) & BAcc. (\%) & Macro-F1 (\%) & AUROC \\',r'\hline']
    for _,r in sm.iterrows():
        lines.append(f"{r.checkpoint_rule.replace('_',' ')} & {r.aggregation} & {100*r.accuracy_mean:.2f} $\\pm$ {100*r.accuracy_sd:.2f} & {100*r.balanced_accuracy_mean:.2f} $\\pm$ {100*r.balanced_accuracy_sd:.2f} & {100*r.macro_f1_mean:.2f} $\\pm$ {100*r.macro_f1_sd:.2f} & {r.auroc_mean:.3f} $\\pm$ {r.auroc_sd:.3f} \\\\")
    lines += [r'\hline',r'\end{tabular}',r'\end{table}']
    (a.out/'copy_inside_main_tex_P16_ADFTD.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(final,indent=2))
if __name__=='__main__':main()
