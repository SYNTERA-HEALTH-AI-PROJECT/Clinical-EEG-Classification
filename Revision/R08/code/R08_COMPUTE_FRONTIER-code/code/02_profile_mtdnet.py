import argparse,json,sys,hashlib,traceback
from pathlib import Path
import pandas as pd
from r08_common import *

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--config',required=True);ap.add_argument('--job-id',type=int)
 ap.add_argument('--task',choices=sorted(TASKS));ap.add_argument('--device',choices=['cpu','cuda']);ap.add_argument('--batch-size',type=int)
 ap.add_argument('--variant',choices=['main','reference','candidate'],default='main')
 ap.add_argument('--first-layer-ch',type=int);ap.add_argument('--lstm-nch',type=int)
 a=ap.parse_args();cfg=read_cfg(a.config)
 if a.job_id is not None:
  jpath=Path(__file__).resolve().parents[1]/'jobs/R08_PROFILING_ASSIGNMENTS.csv'
  job=pd.read_csv(jpath);q=job.loc[job.job_id==a.job_id]
  if len(q)!=1:raise ValueError(f'job-id {a.job_id} unknown')
  task,device,bs=q.iloc[0][['task','device','batch_size']]
  task=str(task);device=str(device);bs=int(bs)
 else:
  if not a.task or not a.device or not a.batch_size:ap.error('Either --job-id or all of --task --device --batch-size required')
  task,device,bs=a.task,a.device,int(a.batch_size)
 import torch
 torch.set_num_threads(int(cfg['profile']['cpu_threads']))
 if device=='cuda' and not torch.cuda.is_available():
  print('CUDA UNAVAILABLE: job skipped, not considered complete',flush=True)
  return
 mc=f"rep_{a.variant}"
 if a.variant=='candidate':
  if a.first_layer_ch is None or a.lstm_nch is None:ap.error('candidate needs --first-layer-ch --lstm-nch')
  mc+=f'_conv{a.first_layer_ch}_lstm{a.lstm_nch}'
 p=Path(cfg['output_root'])/'01_PROFILES'/task/mc/device/f'bs{bs:03d}'
 done=p/'DONE.json';p.mkdir(parents=True,exist_ok=True)
 if done.is_file() and (p/'PROFILE.json').is_file():print('ALREADY COMPLETE',done);return
 prog=p/'PROGRESS.json';lg=p/'progress.log'
 log(lg,f'START {task} {mc} {device} batch={bs}')
 status(prog,status='RUNNING',stage='loading_model',task=task,variant=mc,device=device,batch_size=bs)
 try:
  model,kwargs=model_instance(cfg,task,reference=(a.variant=='reference'),first_layer_ch=a.first_layer_ch if a.variant=='candidate' else None,lstm_nch=a.lstm_nch if a.variant=='candidate' else None)
  source='STRUCTURAL_ONLY';mode='untrained'
  if a.variant=='main':
   source=use_r06_checkpoint(cfg,model,task,device);mode='trained' if source.startswith('TRAINED_') else 'untrained'
  nchan,length,nclass=TASKS[task]
  modinfo={
   'model':'MTDNet_RNN_EEG','variant':mc,'task':task,'source_weights':source,
   'source_verification':mode,'model_kwargs':kwargs,'input_shape':[bs,nchan,length],
   'model_source_sha256':file_hash(init_repo(cfg)),
   'parameters_trainable':int(sum(v.numel() for v in model.parameters() if v.requires_grad)),
   'parameters_total':int(sum(v.numel() for v in model.parameters())),
   'model_weight_bytes':int(sum(v.numel()*v.element_size() for v in model.parameters())),
   'weight_storage_mb':float(sum(v.numel()*v.element_size() for v in model.parameters())/1024**2),
  }
  status(prog,status='RUNNING',stage='counting_operations')
  model=model.to(device).eval()
  log(lg,'COUNTING MACs using Conv/Linear/LSTM hooks')
  x=torch.randn(1,nchan,length,device=device)
  m=analytic_macs(model,x)
  # Individual-window arithmetic is measured using batch=1 and does not change with profiling batch size.
  if device=='cuda':torch.cuda.empty_cache()
  status(prog,status='RUNNING',stage='latency_benchmark')
  log(lg,f'BENCHMARK warmup={cfg["profile"]["warmup"]} iterations={cfg["profile"]["iterations"]}')
  v=benchmark(model,(nchan,length),device,bs,int(cfg['profile']['warmup']),int(cfg['profile']['iterations']),torch,int(cfg['profile']['cpu_threads']))
  h=system_info(torch,device)
  hardware_id=hashlib.sha256(json.dumps(h,sort_keys=True).encode()).hexdigest()[:12]
  N=int(cfg['profile'].get('participant_windows_for_estimate',600))
  result={**modinfo,**m,**v,**h,'hardware_id':hardware_id,
     'estimated_participant_windows':N,'estimated_participant_latency_ms':float(N*v['latency_ms_per_window_p50']),
     'participant_latency_scope':'NAIVE_EXTRAPOLATION only; ignores file I/O, normalization and batching inefficiency',
     'device':device,'batch_size':bs,'status':'COMPLETE'}
  atomic_json(p/'PROFILE.json',result);atomic_json(done,{'status':'COMPLETE','hardware_id':hardware_id})
  status(prog,status='COMPLETE',stage='saved',latency_ms_p50_batch=v['latency_ms_p50_batch'],estimated_macs=m['estimated_macs'])
  log(lg,f'DONE params={result["parameters_trainable"]} MACs={m["estimated_macs"]:,} FLOPs(2x)={m["estimated_flops_2x"]:,} p50={v["latency_ms_p50_batch"]:.3f}ms')
 except Exception as e:
  status(prog,status='FAILED',error=repr(e));log(lg,'ERROR '+traceback.format_exc());raise

if __name__=='__main__':main()
