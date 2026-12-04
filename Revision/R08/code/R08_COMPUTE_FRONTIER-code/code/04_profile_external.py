"""Profile an external model only when its exact original architecture is available.

Two loaders:
  --torchscript /path/model.ts
  --factory module:function --factory-config-json '{"...":...}' --weights /path/best.pt

Strict state_dict load is mandatory; this avoids silently profiling a different EEGNet.
A compatible but inferred network DOES NOT count as verified architecture.
"""
import argparse,sys,json,hashlib,importlib,traceback
from pathlib import Path
from r08_common import *

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--config',required=True);ap.add_argument('--task',choices=sorted(TASKS),required=True)
 ap.add_argument('--model-name',required=True);ap.add_argument('--device',choices=['cpu','cuda'],required=True)
 ap.add_argument('--batch-size',type=int,default=1);ap.add_argument('--torchscript')
 ap.add_argument('--factory',help='Exact python implementation as module_name:constructor_fn')
 ap.add_argument('--factory-config-json',default='{}');ap.add_argument('--module-dir');ap.add_argument('--weights',help='R04 best.pt, dict model key or plain torch state dict')
 ap.add_argument('--allow-random-structure',action='store_true',help='Use only for complexity comparison; not validated accuracy')
 a=ap.parse_args()
 if bool(a.torchscript)==bool(a.factory):ap.error('Specify exactly one: --torchscript OR --factory')
 if not a.torchscript and not a.weights and not a.allow_random_structure:ap.error('--weights required unless --allow-random-structure is explicitly set')
 cfg=read_cfg(a.config);import torch
 torch.set_num_threads(int(cfg['profile']['cpu_threads']))
 if a.device=='cuda' and not torch.cuda.is_available():print('SKIP: CUDA unavailable',flush=True);return
 out=Path(cfg['output_root'])/'01_PROFILES'/a.task/a.model_name/a.device/f'bs{a.batch_size:03d}'
 out.mkdir(parents=True,exist_ok=True);lg=out/'progress.log';progress=out/'PROGRESS.json'
 if (out/'DONE.json').exists():print('ALREADY COMPLETE',out);return
 log(lg,f'BEGIN {a.model_name} {a.task} {a.device} bs={a.batch_size}')
 status(progress,status='RUNNING',stage='loading_model')
 try:
  shape=TASKS[a.task];source='EXACT_EXTERNAL_MODEL';source_hash=None
  if a.torchscript:
   path=Path(a.torchscript)
   if not path.is_file():raise FileNotFoundError(path)
   model=torch.jit.load(str(path),map_location='cpu').eval();source_hash=file_hash(path);source='TORCHSCRIPT_EXPORTED'
  else:
   if a.module_dir:sys.path.insert(0,str(Path(a.module_dir).resolve()))
   mod,sep,fn=a.factory.partition(':')
   if not sep:raise ValueError('factory must have module:function format')
   modobj=importlib.import_module(mod)
   f=getattr(modobj,fn)
   model=f(**json.loads(a.factory_config_json))
   source_file=getattr(modobj,'__file__',None)
   source_hash=file_hash(source_file) if source_file and Path(source_file).is_file() else None
   if a.weights:
    checkpoint=torch.load(a.weights,map_location='cpu',weights_only=True)
    if isinstance(checkpoint,dict) and 'model' in checkpoint:state=checkpoint['model']
    elif isinstance(checkpoint,dict) and 'state' in checkpoint:state=checkpoint['state']
    else:state=checkpoint
    model.load_state_dict(state,strict=True)
   else:source='STRUCTURE_ONLY_UNTRAINED'
  model=model.eval().to(a.device)
  xx=torch.randn(1,shape[0],shape[1],device=a.device)
  def pass_x(x):
   # EEGNet normally expects (B,1,C,T); other custom factories may use (B,C,T).
   if a.model_name.lower().startswith('eegnet'):
    return x.unsqueeze(1)
   return x
  with torch.inference_mode():
   logits=model(pass_x(xx))
  if tuple(logits.shape)!=(1,shape[2]):raise RuntimeError(f'Unexpected model logits shape {tuple(logits.shape)}; expected (1,{shape[2]})')
  # Wrapper: forward output only; nested original module hooks remain operative.
  class Wrap(torch.nn.Module):
   def __init__(self,m):super().__init__();self.m=m
   def forward(self,x):return self.m(pass_x(x))
  wrapped=Wrap(model).eval()
  macs=analytic_macs(wrapped,xx)
  params=int(sum(t.numel() for t in model.parameters()))
  v=benchmark(wrapped,shape[:2],a.device,int(a.batch_size),cfg['profile']['warmup'],cfg['profile']['iterations'],torch,cfg['profile']['cpu_threads'])
  hardware=system_info(torch,a.device)
  hardware_id=hashlib.sha256(json.dumps(hardware,sort_keys=True).encode()).hexdigest()[:12]
  result={'status':'COMPLETE','model':a.model_name,'task':a.task,'external_source':source,'external_source_sha256':source_hash,'parameters_trainable':params,
          'estimated_macs':macs['estimated_macs'],'estimated_flops_2x':macs['estimated_flops_2x'],
          'counting_note':macs['macs_definition'],'source_weights':str(a.weights) if a.weights else None,
          'batch_size':a.batch_size,'device':a.device,'hardware_id':hardware_id,**hardware,**v}
  atomic_json(out/'PROFILE.json',result);atomic_json(out/'DONE.json',{'status':'COMPLETE'})
  status(progress,status='COMPLETE',stage='saved',latency_ms=v['latency_ms_p50_batch'])
  log(lg,f'DONE | params={params:,}, MACs={macs["estimated_macs"]:,}, p50={v["latency_ms_p50_batch"]:.3f}ms')
 except Exception as e:
  status(progress,status='FAILED',error=repr(e));log(lg,traceback.format_exc());raise
if __name__=='__main__':main()
