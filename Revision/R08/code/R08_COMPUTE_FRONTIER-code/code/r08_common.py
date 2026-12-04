"""R08: audit utilities. Every reported benchmark retains hardware and model metadata.

Important: convolution/linear/LSTM arithmetic is estimated from actual tensor shapes;
these estimates do NOT include all activations, normalization, pooling or data I/O.
A MAC is counted as one multiply-accumulate. FLOPs_2x = 2 * MACs.
"""
from __future__ import annotations
import json, os, sys, time, hashlib, platform, csv, statistics, subprocess, math, re
from pathlib import Path
import numpy as np

TASKS={
 'ASEEG_EC': (19,128,2),
 'ASEEG_EO': (19,128,2),
 'ADFTD_BINARY': (19,500,2),
 'ADFTD_THREECLASS': (19,500,3),
}

def read_cfg(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic_json(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False,default=str),encoding='utf-8');tmp.replace(p)
def status(p,**kw):
 p=Path(p);old={}
 if p.is_file():
  try:old=json.loads(p.read_text())
  except Exception:pass
 old.update(kw);old['last_update_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic_json(p,old)
def log(p,msg):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 line=f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}";print(line,flush=True)
 with p.open('a',encoding='utf-8') as f:f.write(line+'\n')
def file_hash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def init_repo(cfg,setup=False):
 repo=Path(cfg['repo']);src=repo/'src/model.py'
 if setup:
  if not (repo/'.git').is_dir():
   repo.parent.mkdir(parents=True,exist_ok=True)
   subprocess.run(['git','clone',cfg['repo_url'],str(repo)],check=True)
  subprocess.run(['git','-C',str(repo),'fetch','origin',cfg['official_commit']],check=True)
  subprocess.run(['git','-C',str(repo),'checkout','--detach',cfg['official_commit']],check=True)
 if not src.is_file():raise FileNotFoundError(f'Official source missing: {src}; run 01_preflight --setup-repo')
 if (repo/'.git').is_dir():
  sha=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
  if sha!=cfg['official_commit']:raise RuntimeError(f'Official commit mismatch: {sha} != {cfg["official_commit"]}')
 return src

def model_instance(cfg,task,first_layer_ch=None,lstm_nch=None,reference=False):
 src=init_repo(cfg)
 sys.path.insert(0,str(src.parent))
 from model import RNN_EEG
 nchan,nsamp,nclass=TASKS[task]
 mc=(cfg.get('reference_model_config') if reference else cfg['profile']['model_config'])
 if mc is None:raise ValueError('reference_model_config is null: verified original config not provided')
 kw=dict(mc);kw['in_nch']=nchan;kw['out_nch']=nclass
 if first_layer_ch is not None:kw['first_layer_ch']=int(first_layer_ch)
 if lstm_nch is not None:kw['lstm_nch']=int(lstm_nch)
 return RNN_EEG(**kw),kw

def resolve_r06(cfg):
 for loc in cfg['r06_root_candidates']:
  p=Path(loc)
  if (p/'01_FACTORIAL').is_dir():return p
 return None

def use_r06_checkpoint(cfg,model,task,device):
 """Optional exact frozen R06 weights for ASEEG; strictly check source fingerprint."""
 if task not in ('ASEEG_EC','ASEEG_EO'):return 'STRUCTURE_ONLY_ADFTD'
 import torch
 r=resolve_r06(cfg)
 if r is None:return 'STRUCTURE_ONLY_R06_NOT_FOUND'
 ck=r/'01_FACTORIAL'/task/'rep01_fold1_seed2026_trainALL'/'best.pt'
 if not ck.is_file():return 'STRUCTURE_ONLY_CHECKPOINT_NOT_FOUND'
 obj=torch.load(ck,map_location='cpu',weights_only=True)
 expected=obj.get('model_sha256')
 actual=file_hash(init_repo(cfg))
 if expected and expected!=actual:raise RuntimeError('Checkpoint/source SHA256 mismatch; refuse to benchmark as trained R06')
 model.load_state_dict(obj['state'],strict=True)
 return 'TRAINED_R06_REP01_FOLD1_SEED2026'

def system_info(torch,device):
 info={
  'platform':platform.platform(),'python':platform.python_version(),
  'torch':torch.__version__,'cuda_version':torch.version.cuda,
  'device':device,'cpu':platform.processor() or platform.machine(),
  'torch_num_threads':torch.get_num_threads(),'torch_num_interop_threads':torch.get_num_interop_threads()
 }
 if device.startswith('cuda'):
  info['gpu']=torch.cuda.get_device_name(torch.device(device))
  info['gpu_total_memory_gb']=float(torch.cuda.get_device_properties(torch.device(device)).total_memory/1024**3)
 else:info['gpu']=None;info['gpu_total_memory_gb']=None
 return info

def analytic_macs(model,x):
 """Counts MACs for Conv1d/2d/3d, Linear, LSTM, GRU using executed module I/O.
 Other functions are uncounted, including BN, pooling, softmax and nonlinear gates.
 """
 import torch
 import torch.nn as nn
 total={'conv':0,'linear':0,'recurrent':0};seen=[];handles=[]
 def hook(m,inp,out):
  try:
   if isinstance(m,(nn.Conv1d,nn.Conv2d,nn.Conv3d)):
    vol=np.prod(m.kernel_size);macs=int(out.numel())*(m.in_channels//m.groups)*int(vol)
    total['conv']+=macs;seen.append((m.__class__.__name__,macs))
   elif isinstance(m,nn.Linear):
    macs=int(out.numel())*m.in_features;total['linear']+=macs;seen.append(('Linear',macs))
   elif isinstance(m,(nn.LSTM,nn.GRU)):
    a=inp[0];B,T=(int(a.shape[0]),int(a.shape[1])) if m.batch_first else (int(a.shape[1]),int(a.shape[0]))
    dirs=2 if m.bidirectional else 1;gates=4 if isinstance(m,nn.LSTM) else 3
    ni=int(m.input_size);H=int(m.hidden_size);proj=int(getattr(m,'proj_size',0))
    if proj:raise ValueError('Projected recurrent layers need separate MAC accounting')
    nmac=0
    for l in range(m.num_layers):
     in_dim=ni if l==0 else H*dirs
     nmac+=dirs*B*T*gates*H*(in_dim+H)
    total['recurrent']+=nmac;seen.append((m.__class__.__name__,nmac))
  except Exception as exc:raise RuntimeError(f'MAC counting failed in {type(m).__name__}: {exc}') from exc
 for m in model.modules():
  if isinstance(m,(nn.Conv1d,nn.Conv2d,nn.Conv3d,nn.Linear,nn.LSTM,nn.GRU)):
   handles.append(m.register_forward_hook(hook))
 try:
    model.eval()
    with torch.inference_mode(): model(x)
 finally:
  for h in handles:h.remove()
 t=sum(total.values())
 return {'conv_macs':total['conv'],'linear_macs':total['linear'],'recurrent_macs':total['recurrent'],
  'estimated_macs':int(t),'estimated_flops_2x':int(t*2),'measured_modules':seen,
  'macs_definition':'conv+linear+recurrent matrix products; 1 MAC=2 arithmetic FLOPs; excludes pooling, BN, activations, softmax, most elementwise and data loading'}

def benchmark(model,shape,device,bs,warmup,iterations,torch,cpu_threads=2):
 import psutil
 if device=='cpu':torch.set_num_threads(int(cpu_threads))
 obj=torch.device(device)
 model=model.to(obj).eval()
 torch.manual_seed(42)
 x=torch.randn((bs,)+tuple(shape),device=obj)
 proc=psutil.Process(os.getpid())
 if device.startswith('cuda'):torch.cuda.synchronize(obj)
 rss_before=float(proc.memory_info().rss/1024**2)
 for _ in range(warmup):
    model.eval()
    with torch.inference_mode(): model(x)
 if device.startswith('cuda'):
  torch.cuda.synchronize(obj);torch.cuda.reset_peak_memory_stats(obj)
 rss_warm=float(proc.memory_info().rss/1024**2)
 timings=[]
 for i in range(iterations):
  if device.startswith('cuda'):torch.cuda.synchronize(obj)
  t0=time.perf_counter()
  with torch.inference_mode():
   y=model(x)
   # Include probability conversion only in the timing definition.
   y=torch.softmax(y,dim=-1)
  if device.startswith('cuda'):torch.cuda.synchronize(obj)
  timings.append((time.perf_counter()-t0)*1000.)
 rss_after=float(proc.memory_info().rss/1024**2)
 arr=np.array(timings,float)
 result={'latency_ms_p50_batch':float(np.median(arr)),'latency_ms_p95_batch':float(np.quantile(arr,.95)),
  'latency_ms_mean_batch':float(np.mean(arr)),
  'latency_ms_per_window_p50':float(np.median(arr)/bs),
  'throughput_windows_per_s':float(bs*1000/np.mean(arr)),
  'cpu_rss_before_mb':rss_before,'cpu_rss_after_warmup_mb':rss_warm,'cpu_rss_after_mb':rss_after,
  'cpu_rss_delta_mb':float(rss_after-rss_before),
  'gpu_peak_allocated_mb':float(torch.cuda.max_memory_allocated(obj)/1024**2) if device.startswith('cuda') else None,
  'gpu_peak_reserved_mb':float(torch.cuda.max_memory_reserved(obj)/1024**2) if device.startswith('cuda') else None,
  'gpu_memory_baseline_note':'cuda peak covers live tensors after warmup; CPU RSS is a process-level proxy, not a true peak',
  'timing_scope':'forward pass and softmax only, preallocated tensor, excludes EEG file I/O and normalization',
  'warmup':warmup,'iterations':iterations,'batch_size':bs}
 return result
