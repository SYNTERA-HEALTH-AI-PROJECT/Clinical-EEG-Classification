import argparse,json,importlib,sys
from pathlib import Path
from r08_common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--setup-repo',action='store_true');a=ap.parse_args()
 cfg=read_cfg(a.config);src=init_repo(cfg,setup=a.setup_repo)
 import torch
 out=Path(cfg['output_root'])/'00_PREFLIGHT';out.mkdir(parents=True,exist_ok=True)
 tasks=[]
 for task,(ch,t,classes) in TASKS.items():
  m,kw=model_instance(cfg,task)
  x=torch.randn(1,ch,t)
  m.eval()
  with torch.inference_mode():y=m(x)
  if tuple(y.shape)!=(1,classes):raise RuntimeError(f'{task} unexpected logits shape: {tuple(y.shape)}')
  tasks.append({'task':task,'input':[1,ch,t],'output':list(y.shape),'params':sum(z.numel() for z in m.parameters()),'kwargs':kw})
 print('OFFICIAL SOURCE CHECK:',src)
 print('GPU available:',torch.cuda.is_available())
 for row in tasks:print(row)
 r06=resolve_r06(cfg)
 print('R06 path:',str(r06) if r06 else 'NOT FOUND (structural profiling possible)')
 rr=cfg.get('r04_task_roots',{})
 for task in TASKS:
  hints=[str(Path(p)/task) for p in cfg.get('r04_base_candidates',[])]
  candidates=([rr[task]] if rr.get(task) else [])+hints
  found=next((p for p in candidates if (Path(p)/'06_FINAL/all_baseline_summary.csv').is_file()),None)
  print('R04',task,found or 'NOT FOUND (score import requires fix)')
 atomic_json(out/'PREFLIGHT.json',{'status':'PASS','source':str(src),'source_sha256':file_hash(src),'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'r06_found':r06 is not None,'tasks':tasks})
 print('PREFLIGHT PASS')
if __name__=='__main__':main()
