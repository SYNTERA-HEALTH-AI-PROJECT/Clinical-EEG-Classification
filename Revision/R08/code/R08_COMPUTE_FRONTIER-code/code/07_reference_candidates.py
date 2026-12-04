"""Reference-config reconciliation grid. NOT identification of the original author's model.

A candidate matching published count alone is insufficient to establish original configuration.
Use explicit `reference_model_config` (verified from original experiment config)
and 02_profile_mtdnet.py --variant reference to reproduce it.
"""
import argparse,json,math
from pathlib import Path
import pandas as pd
from r08_common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--task',choices=sorted(TASKS),default='ADFTD_BINARY');a=ap.parse_args();cfg=read_cfg(a.config)
 import torch
 torch.set_num_threads(int(cfg['profile']['cpu_threads']))
 out=Path(cfg['output_root'])/'04_REFERENCE_AUDIT';out.mkdir(parents=True,exist_ok=True)
 ref=cfg['reported_paper_reference'];rows=[]
 variants=[]
 for w in cfg['profile']['candidate_first_layer_ch']:
  for h in cfg['profile']['candidate_lstm_nch']:variants.append((int(w),int(h),'candidate_not_verified'))
 if cfg.get('reference_model_config'):
  kw=cfg['reference_model_config'];variants.append((kw['first_layer_ch'],kw['lstm_nch'],'explicit_reference_from_config'))
 for w,h,label in variants:
  model,kw=model_instance(cfg,a.task,first_layer_ch=w,lstm_nch=h,reference=(label=='explicit_reference_from_config'))
  params=sum(t.numel() for t in model.parameters())
  x=torch.randn((1,)+TASKS[a.task][:2])
  ops=analytic_macs(model,x)
  rows.append({'task':a.task,'source_type':label,'first_layer_ch':w,'lstm_nch':h,
   'post_lin_weights':json.dumps(kw.get('post_lin_weights')),'parameters':params,
   'estimated_macs':ops['estimated_macs'],'estimated_flops_2x':ops['estimated_flops_2x'],
   'diff_parameters_from_paper_approx':int(params-ref['parameters_approx']),
   'diff_flops2x_from_paper_approx':int(ops['estimated_flops_2x']-ref['flops_approx'])})
  print(f'{label} first_layer={w} LSTM={h}: {params} params, {ops["estimated_macs"]} MAC, {ops["estimated_flops_2x"]} FLOPs(2x)',flush=True)
 pd.DataFrame(rows).to_csv(out/f'R08_{a.task}_configuration_candidates.csv',index=False)
 atomic_json(out/'AUDIT_STATUS.json',{
  'status':'CONFIGURATION_VERIFIED_BY_USER' if cfg.get('reference_model_config') else 'ORIGINAL_CONFIGURATION_UNRESOLVED',
  'paper_reported':ref,'warning':'Parameter-count match does not establish reference architecture; FLOP convention, input lengths and source script must be verified.'})
if __name__=='__main__':main()
