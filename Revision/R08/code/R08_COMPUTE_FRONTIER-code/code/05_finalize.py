import argparse,json,math,collections
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from r08_common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--allow-partial',action='store_true');a=ap.parse_args()
 cfg=read_cfg(a.config);root=Path(cfg['output_root']);out=root/'03_FINAL';out.mkdir(parents=True,exist_ok=True)
 paths=sorted((root/'01_PROFILES').rglob('PROFILE.json'))
 rows=[]
 for p in paths:
  try:
   j=json.loads(p.read_text());j.pop('measured_modules',None);j.pop('model_kwargs',None)
   if j.get('status')=='COMPLETE':rows.append(j)
  except Exception as e:print('SKIPPING BAD PROFILE',p,str(e))
 prof=pd.DataFrame(rows)
 if not prof.empty:prof.to_csv(out/'R08_measured_profile_metrics.csv',index=False)
 sc=root/'02_SCORES/R04_SCORES.csv';scores=pd.read_csv(sc) if sc.is_file() else pd.DataFrame()
 expected_cpu=len(TASKS)*len(cfg['profile']['batch_sizes'])
 completed_cpu=sum(str(d.get('model'))=='MTDNet_RNN_EEG' and str(d.get('variant'))=='rep_main' and str(d.get('device'))=='cpu' for d in rows)
 if (not a.allow_partial) and (completed_cpu<expected_cpu or scores.empty):
  raise RuntimeError(f'Cannot finalize: main CPU profiles {completed_cpu}/{expected_cpu}; R04 score rows={len(scores)}. Use --allow-partial for exploratory compilation.')
 if scores.empty:print('NOTE: No R04 scores imported; frontier comparison incomplete')
 if prof.empty:print('NOTE: No measured profiles')
 outrows=[]
 for _,r in scores.iterrows():
  task=str(r.task);bas=str(r.baseline);typ='MTDNet' if bas.startswith('MTDNet_') else ('EEGNet' if bas.startswith('EEGNet_') else 'unmeasured')
  q=pd.DataFrame()
  if not prof.empty:
   q=prof[prof['task'].eq(task)&prof['device'].eq('cpu')&prof['batch_size'].eq(1)]
   if typ=='MTDNet':q=q[q['model'].eq('MTDNet_RNN_EEG')&q['variant'].eq('rep_main')]
   elif typ=='EEGNet':q=q[q['model'].eq('EEGNet_canonical')]
   else:q=q.iloc[0:0]
  result={'task':task,'baseline':bas,'balanced_accuracy':r.balanced_accuracy_mean,'auroc':r.auroc_mean,
          'accuracy':r.accuracy_mean,'params':np.nan,'estimated_macs':np.nan,'estimated_flops_2x':np.nan,
          'cpu_latency_ms_p50_per_window':np.nan,'hardware_id':None,'complexity_status':'NOT_MEASURED'}
  if len(q):
   # One hardware ID only; prefer deterministic first path but do not combine hardware when plotting.
   x=q.iloc[0];result.update({'params':x.get('parameters_trainable'),'estimated_macs':x.get('estimated_macs'),
    'estimated_flops_2x':x.get('estimated_flops_2x'),'cpu_latency_ms_p50_per_window':x.get('latency_ms_per_window_p50'),
    'hardware_id':x.get('hardware_id'),'complexity_status':'MEASURED_MODEL_PATH_WITH_DEFINED_CONVENTION'})
  outrows.append(result)
 joined=pd.DataFrame(outrows)
 if not joined.empty:joined.to_csv(out/'R08_accuracy_complexity_all_baselines.csv',index=False)
 reported=cfg['reported_paper_reference'];paper={
  'published_parameters_approx':reported.get('parameters_approx'),
  'published_flops_approx':reported.get('flops_approx'),
  'published_units':'FLOPs (original publication convention must be checked)',
  'reference_model_configuration_verified':cfg.get('reference_model_config') is not None,
  'comparison_policy':'Never treat published paper counts as measured on the current input; reference configuration must be independently verified and instantiated.'}
 atomic_json(out/'R08_published_reference_notes.json',paper)
 # Use figures that do NOT pretend missing baselines have zero cost.
 for task in TASKS:
  if joined.empty:break
  d=joined[joined.task.eq(task)].copy()
  if not len(d):continue
  fig,ax=plt.subplots(figsize=(8,4.9))
  measured=d[d.estimated_flops_2x.notna()]
  for _,r in measured.iterrows():
   ax.scatter(r.estimated_flops_2x/1e6,r.balanced_accuracy,s=65)
   ax.annotate(r.baseline,(r.estimated_flops_2x/1e6,r.balanced_accuracy),xytext=(5,4),textcoords='offset points',fontsize=8)
  ax.set_xlabel('Estimated MFLOPs per window (2 x counted MACs; partial op coverage)')
  ax.set_ylabel('Repeated participant-disjoint balanced accuracy')
  ax.set_ylim(0,1)
  ax.set_title(task+' | accuracy-compute, verified profiles only')
  if len(measured)==0:
   ax.text(.5,.5,'No compatible model profiles measured',transform=ax.transAxes,ha='center')
  if len(d)>len(measured):
   ax.text(.02,.02,f'{len(d)-len(measured)} baseline(s) excluded: no measured FLOPs',transform=ax.transAxes,fontsize=8)
  fig.tight_layout()
  fig.savefig(out/f'R08_{task}_accuracy_FLOPs.png',dpi=300,bbox_inches='tight')
  fig.savefig(out/f'R08_{task}_accuracy_FLOPs.pdf',bbox_inches='tight')
  plt.close(fig)
 if not prof.empty:
  d=prof[(prof['device']=='cpu')&(prof['batch_size']==1)&(prof['model']=='MTDNet_RNN_EEG')&(prof['variant']=='rep_main')]
  if len(d):
   fig,ax=plt.subplots(figsize=(7,4.5));ax.bar(d.task,d.latency_ms_p50_batch);ax.set_ylabel('CPU p50 latency (ms per 1-s window)');ax.tick_params(axis='x',rotation=18);fig.tight_layout();fig.savefig(out/'R08_CPU_latency.png',dpi=300,bbox_inches='tight');fig.savefig(out/'R08_CPU_latency.pdf',bbox_inches='tight');plt.close(fig)
 complete=(completed_cpu>=expected_cpu and not scores.empty)
 atomic_json(out/'R08_STATUS.json',{'status':'COMPLETE_CPU_CORE_ONLY' if complete else 'PARTIAL',
   'required_cpu_models':expected_cpu,'completed_cpu_models':completed_cpu,
   'gpu_models_not_required':True,'external_model_coverage':not prof.empty and any(prof.model.ne('MTDNet_RNN_EEG')),
   'scores_imported':not scores.empty,'n_profile_rows':len(prof),'n_baseline_score_rows':len(scores),
   'published_reference_configuration_verified':paper['reference_model_configuration_verified'],
   'warning':'COMPLETE_CPU_CORE_ONLY does not mean the full reviewer M9 is closed. Original reference config, EEGNet and classical inference models, CPU benchmark on same hardware and actual edge measurements may still need completion.'})
 print('FINAL REPORT',out,'CPU profiles',completed_cpu,'/',expected_cpu,'score rows',len(scores),'full',complete)
if __name__=='__main__':main()
