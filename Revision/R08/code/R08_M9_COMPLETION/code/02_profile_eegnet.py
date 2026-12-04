#!/usr/bin/env python3
"""Benchmarks the EXACT supplied R04 EEGNet source with strict checkpoint loading.
No network is invented. This command will error clearly if the source is unavailable.
"""
import argparse,sys,os,json,hashlib,importlib.util,inspect,traceback,time
from pathlib import Path
from r08_common import analytic_macs,benchmark,system_info

SHAPES={'ASEEG_EC':(19,128,2),'ASEEG_EO':(19,128,2),'ADFTD_BINARY':(19,500,2),'ADFTD_THREECLASS':(19,500,3)}

def find_ckpt(base,task):
 root=Path(base)
 for cand in (root/task/'05_EEGNET/runs/rep01_fold1_seed2026/best.pt',root/'05_EEGNET/runs/rep01_fold1_seed2026/best.pt'):
  if cand.is_file():return cand
 return None

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()

def writejson(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str));temp.replace(p)

def load_py(path):
 import torch
 src=Path(path)
 if not src.is_file() or src.suffix!='.py':raise FileNotFoundError(f'Exact R04 EEGNet Python source is required (not checkpoint only): {path}')
 sys.path.insert(0,str(src.parent))
 name='_r04_eegnet_'+sha(src)[:10]
 spec=importlib.util.spec_from_file_location(name,str(src));mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 return mod

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--source-root',required=True,help='Read-only ASEEG project source root')
 ap.add_argument('--output-root',required=True,help='ASEEG2 R08 output root')
 ap.add_argument('--r04-base',help='R04_BASELINES_CONFOUNDS_RESUME root')
 ap.add_argument('--task',choices=list(SHAPES),default='ASEEG_EC')
 ap.add_argument('--model-py',required=True,help='The actual R04 training source defining EEGNet, NOT a guessed replacement')
 ap.add_argument('--factory',required=True,help='Exact class/function name e.g. EEGNetCanonical')
 ap.add_argument('--kwargs-json',default='{}',help='Exact constructor args from R04 training script')
 ap.add_argument('--checkpoint',help='Optional exact best.pt override')
 ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 ap.add_argument('--batch-size',type=int,default=1)
 ap.add_argument('--warmup',type=int,default=8)
 ap.add_argument('--iterations',type=int,default=40)
 ap.add_argument('--cpu-threads',type=int,default=2)
 a=ap.parse_args()
 import torch
 torch.set_num_threads(a.cpu_threads)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but not available; rerun --device cpu')
 base=a.r04_base or str(Path(a.source_root)/'Revision/CLINICAL_EEG_REVISION_RESULTS/R04_BASELINES_CONFOUNDS_RESUME')
 ck=Path(a.checkpoint) if a.checkpoint else find_ckpt(base,a.task)
 if not ck or not ck.is_file():raise FileNotFoundError(f'R04 best.pt missing for {a.task}. Supply --checkpoint path, or --r04-base {base}.')
 mod=load_py(a.model_py)
 fn=getattr(mod,a.factory,None)
 if fn is None:raise ValueError(f'No {a.factory!r} in {a.model_py}; available EEGNet classes/functions: {[n for n in dir(mod) if "eegnet" in n.lower()]}')
 kwargs=json.loads(a.kwargs_json)
 model=fn(**kwargs)
 if not isinstance(model,torch.nn.Module):raise TypeError('Factory did not return torch.nn.Module')
 checkpoint=torch.load(ck,map_location='cpu',weights_only=True)
 state=checkpoint.get('model',checkpoint.get('state',checkpoint)) if isinstance(checkpoint,dict) else checkpoint
 if not isinstance(state,dict):raise ValueError(f'Checkpoint does not contain state dict: {ck}')
 # Essential: do not silently ignore mismatch; loader refuses approximate architecture.
 model.load_state_dict(state,strict=True)
 model.eval().to(a.device)
 chans,samples,classes=SHAPES[a.task]
 in_modes=['B1CT','BCT','BCT1'];best_mode=None;errs=[]
 for mode in in_modes:
  x=torch.zeros(1,chans,samples,device=a.device)
  inp=(x.unsqueeze(1) if mode=='B1CT' else (x.unsqueeze(-1) if mode=='BCT1' else x))
  try:
   with torch.inference_mode():yy=model(inp)
   if not isinstance(yy,torch.Tensor) or list(yy.shape)!=[1,classes]:
    raise ValueError(f'Expected logits [1,{classes}], got {type(yy)} {getattr(yy,"shape",None)}')
   best_mode=mode;break
  except Exception as e:errs.append(f'{mode}: {e!r}')
 if best_mode is None:raise RuntimeError('Strict weights loaded but input/output test failed: '+str(errs))
 class Wrap(torch.nn.Module):
  def __init__(self,m,mode):super().__init__();self.m=m;self.mode=mode
  def forward(self,x):
   if self.mode=='B1CT':x=x.unsqueeze(1)
   if self.mode=='BCT1':x=x.unsqueeze(-1)
   return self.m(x)
 wrapped=Wrap(model,best_mode).eval()
 dummy=torch.zeros(1,chans,samples,device=a.device)
 ops=analytic_macs(wrapped,dummy)
 stat=benchmark(wrapped,(chans,samples),a.device,a.batch_size,a.warmup,a.iterations,torch,cpu_threads=a.cpu_threads)
 info=system_info(torch,a.device)
 out=Path(a.output_root)/'01_PROFILES'/a.task/'EEGNet_canonical'/a.device/f'bs{a.batch_size:03d}'
 measured={'status':'COMPLETE','task':a.task,'model':'EEGNet_canonical','source_class':a.factory,'source_file':str(Path(a.model_py).resolve()),'source_sha256':sha(a.model_py),'checkpoint_file':str(ck),'checkpoint_sha256':sha(ck),'strict_load':True,'source_provenance_status':'USER_SUPPLIED_SOURCE_CODE_CHECKPOINT_STRICT_MATCH',
 'constructor_kwargs':kwargs,'detected_input_mode':best_mode,'input_shape':[a.batch_size,chans,samples],
 'parameters_trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),
 'parameters_total':sum(p.numel() for p in model.parameters()),'estimated_macs':ops['estimated_macs'],'estimated_flops_2x':ops['estimated_flops_2x'],
 'counting_note':ops['macs_definition'],'hardware':info,'device':a.device,'batch_size':a.batch_size,**stat}
 writejson(out/'PROFILE.json',measured)
 writejson(out/'DONE.json',{'status':'COMPLETE','source_sha256':measured['source_sha256'],'checkpoint_sha256':measured['checkpoint_sha256']})
 print('EEGNET PROFILE COMPLETE',a.task,'device=',a.device,'params',measured['parameters_trainable'],'MACs',measured['estimated_macs'],'p50 ms',stat['latency_ms_p50_batch'],'\nOUTPUT',out,flush=True)

if __name__=='__main__':main()
