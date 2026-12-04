import argparse,json
from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from r04_common import *
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--task',required=True,choices=TASKS);a=ap.parse_args();cfg=load_config(a.config);task=a.task;base=Path(cfg['output_root'])/task;out=base/'06_FINAL';out.mkdir(parents=True,exist_ok=True);frames=[]
 p=base/'01_TRIVIAL_METADATA/fold_metrics.csv'
 if p.is_file():frames.append(pd.read_csv(p))
 p=base/'03_CLASSICAL/fold_metrics.csv'
 if p.is_file():frames.append(pd.read_csv(p))
 p=base/'05_EEGNET/EEGNet_fold_seed_metrics.csv'
 if p.is_file():frames.append(pd.read_csv(p))
 if not frames:raise RuntimeError('No R04 baseline metrics found')
 R=pd.concat(frames,ignore_index=True,sort=False);R.to_csv(out/'all_baseline_metrics.csv',index=False);R.groupby('baseline')[['accuracy','balanced_accuracy','macro_f1','auroc','brier','ece','log_loss']].agg(['mean','std']).to_csv(out/'all_baseline_summary.csv')
 d=load_r03_pd_predictions(cfg,task);m=[]
 for (rep,seed),g in d.groupby(['repeat','seed']):
  if g.participant_id.duplicated().any():raise RuntimeError('PD duplicate')
  P=(g.mean_probability.to_numpy(float) if task.startswith('ASEEG_') else g.p1.to_numpy(float)) if task!='ADFTD_THREECLASS' else g[['p0','p1','p2']].to_numpy(float);m.append({'task':task,'baseline':'MTDNet_R03_participant_disjoint','repeat':rep,'seed':seed,**compute_metrics(g.y,P)})
 M=pd.DataFrame(m);M.to_csv(out/'MTDNet_reference_metrics.csv',index=False);M.groupby('baseline')[['accuracy','balanced_accuracy','macro_f1','auroc','brier','ece','log_loss']].agg(['mean','std']).to_csv(out/'MTDNet_reference_summary.csv')
 D=pd.concat([R[['baseline','balanced_accuracy']],M[['baseline','balanced_accuracy']]],ignore_index=True).groupby('baseline').balanced_accuracy.mean().sort_values();fig,ax=plt.subplots(figsize=(8,4.8));ax.barh(D.index,D.values);ax.set(xlabel='Mean balanced accuracy',title=f'R04 baselines - {task}',xlim=(0,1));save_figure(fig,out,f'R04_{task}_balanced_accuracy');plt.close(fig)
 sp=base/'04_CONFOUND/sex_stratified_metrics.csv'
 if sp.is_file():
  X=pd.read_csv(sp)
  if len(X):
   G=X.groupby('sex').auroc.mean();fig,ax=plt.subplots(figsize=(5.5,4.5));ax.bar(G.index.astype(str),G.values);ax.set(xlabel='Recorded sex',ylabel='Mean AUROC',title=f'Sex-stratified MTDNet - {task}',ylim=(0,1));save_figure(fig,out,f'R04_{task}_sex_stratified_auroc');plt.close(fig)
 st={'status':'COMPLETE' if (base/'05_EEGNET/DONE.json').is_file() else 'PARTIAL_WITHOUT_COMPLETE_EEGNET','task':task,'medication':'UNAVAILABLE unless source metadata provide it'};(out/'STATUS.json').write_text(json.dumps(st,indent=2));print('STAGE 06 COMPLETE',out)
if __name__=='__main__':main()
