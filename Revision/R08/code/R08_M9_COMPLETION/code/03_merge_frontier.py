#!/usr/bin/env python3
"""Append measured R04 EEGNet profiling to R08 frontier without altering original files.
A partial frontier is a comparison of measured deep models, not all R04 baselines.
"""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--r08-root',required=True);a=ap.parse_args()
 root=Path(a.r08_root);out=root/'04_M9_CLOSEOUT';out.mkdir(exist_ok=True,parents=True)
 perf=root/'03_FINAL/R08_accuracy_complexity_all_baselines.csv'
 if not perf.is_file():raise FileNotFoundError(perf)
 df=pd.read_csv(perf)
 profs=[]
 for f in root.glob('01_PROFILES/*/EEGNet_canonical/*/bs001/PROFILE.json'):
  d=json.loads(f.read_text())
  if d.get('status')!='COMPLETE' or not d.get('strict_load'):continue
  profs.append(d)
 if profs:
  rec=[]
  for x in profs:
   rec.append({'task':x['task'],'device':x['device'],'model':'EEGNet_canonical','parameters':x['parameters_trainable'],'estimated_macs':x['estimated_macs'],'estimated_flops_2x':x['estimated_flops_2x'], 'latency_ms_p50_per_window':x['latency_ms_per_window_p50'],'input_shape':str(x['input_shape']),'source_sha256':x['source_sha256'],'checkpoint_sha256':x['checkpoint_sha256']})
  pd.DataFrame(rec).to_csv(out/'EEGNet_exact_profiles.csv',index=False)
  for x in rec:
   if x['device']!='cpu':continue
   m=(df.task==x['task'])&(df.baseline=='EEGNet_canonical')
   if m.sum()!=1:raise ValueError(f'Expected exactly one EEGNet row {x["task"]}, got {m.sum()}')
   df.loc[m,'params']=x['parameters'];df.loc[m,'estimated_macs']=x['estimated_macs'];df.loc[m,'estimated_flops_2x']=x['estimated_flops_2x']
   df.loc[m,'cpu_latency_ms_p50_per_window']=x['latency_ms_p50_per_window'];df.loc[m,'complexity_status']='MEASURED_R04_EEGNET_CHECKPOINT_STRICT_SOURCE'
 df.to_csv(out/'R08_accuracy_complexity_all_baselines_WITH_VERIFIED_EEGNET.csv',index=False)
 # Plot only real measured accuracy vs model forward FLOPs; no feature-extraction-incomplete classical rows.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 nfig=0
 for task,part in df.groupby('task'):
  q=part[pd.to_numeric(part.estimated_flops_2x,errors='coerce').notna()].copy()
  if q.empty:continue
  fig,ax=plt.subplots(figsize=(7,4.7))
  for _,r in q.iterrows():
   ax.scatter(r['estimated_flops_2x']/1e6,100*r['balanced_accuracy'])
   ax.annotate(str(r['baseline']).replace('MTDNet_R03_participant_disjoint','MTDNet'),(r['estimated_flops_2x']/1e6,100*r['balanced_accuracy']),xytext=(4,5),textcoords='offset points',fontsize=8)
  ax.set(xlabel='Estimated FLOPs per window (million; 2 per MAC)',ylabel='R04 outer-CV mean balanced accuracy (%)',title=f'{task}: measured model-only complexity')
  ax.grid(alpha=.25);fig.tight_layout()
  fig.savefig(out/f'{task}_measured_deep_frontier.png',dpi=200);fig.savefig(out/f'{task}_measured_deep_frontier.pdf');plt.close(fig);nfig+=1
 print(f'Updated table written. EEGNet profiles={len(profs)}, plots={nfig}. Source report remains separate from original. No classical FLOPs have been fabricated.')

if __name__=='__main__':main()
