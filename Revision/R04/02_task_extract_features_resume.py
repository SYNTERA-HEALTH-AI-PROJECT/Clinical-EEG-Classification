import argparse,gc,json,re
from pathlib import Path
import numpy as np,pandas as pd
from r04_common import *
BANDS=[('delta',1,4),('theta',4,8),('alpha',8,13),('beta',13,30),('gamma',30,45)]
def wf(X,sf):
 X=np.asarray(X,np.float32);X=X-X.mean(-1,keepdims=True);F=np.fft.rfft(X,axis=-1);P=F.real**2+F.imag**2;f=np.fft.rfftfreq(X.shape[-1],1/sf);total=(f>=1)&(f<=45);den=P[...,total].sum(-1)+1e-12;B=np.stack([P[...,(f>=lo)&(f<hi)].sum(-1)/den for _,lo,hi in BANDS],-1);Q=P[...,total];Q=Q/(Q.sum(-1,keepdims=True)+1e-12);E=-(Q*np.log(Q+1e-12)).sum(-1)/np.log(Q.shape[-1]);return B,E
def agg(iterator,sf):
 sb=sb2=se=se2=None;n=0
 for X in iterator:
  B,E=wf(X,sf);a=B.sum(0);a2=(B*B).sum(0);e=E.sum(0);e2=(E*E).sum(0)
  if sb is None:sb=a.copy();sb2=a2.copy();se=e.copy();se2=e2.copy()
  else:sb+=a;sb2+=a2;se+=e;se2+=e2
  n+=len(X);del X,B,E;gc.collect()
 if n==0:raise RuntimeError('No windows')
 mb=sb/n;sdb=np.sqrt(np.maximum(sb2/n-mb*mb,0));me=se/n;sde=np.sqrt(np.maximum(se2/n-me*me,0));r={'n_windows_featured':n}
 for ch in range(mb.shape[0]):
  for j,(name,_,_) in enumerate(BANDS):r[f'{name}_ch{ch+1:02d}_mean']=float(mb[ch,j]);r[f'{name}_ch{ch+1:02d}_sd']=float(sdb[ch,j])
  r[f'specent_ch{ch+1:02d}_mean']=float(me[ch]);r[f'specent_ch{ch+1:02d}_sd']=float(sde[ch])
 return r
def chunks(a,bs=128):
 for i in range(0,len(a),bs):yield a[i:i+bs]
def safe(s):return re.sub(r'[^A-Za-z0-9_.-]+','_',str(s))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--task',required=True,choices=TASKS);ap.add_argument('--max-participants',type=int,default=0);a=ap.parse_args();cfg=load_config(a.config);task=a.task;spec=cfg['data'][task];root=resolve_data_root(cfg,task);sf=float(spec['sfreq']);out=Path(cfg['output_root'])/task/'02_SIGNAL_FEATURES';ck=out/'checkpoints';ck.mkdir(parents=True,exist_ok=True);final=out/f'{task}_participant_bandpower_entropy_features.csv';done=out/'DONE.json'
 if done.is_file() and final.is_file():print('STAGE 02 ALREADY COMPLETE');return
 todo=[]
 if spec['kind']=='aseeg_npz':
  meta=load_task_metadata(cfg,task);todo=[(str(x),None) for x in meta.participant_id]
 else:
  ann=pd.read_csv(root/spec['annotation']);pid=canonical_pid_col(ann);todo=[(str(k),g.copy()) for k,g in ann.groupby(pid,sort=True)]
 processed=0
 for participant,g in todo:
  cp=ck/f'{safe(participant)}.csv'
  if cp.is_file():continue
  if a.max_participants and processed>=a.max_participants:break
  if spec['kind']=='aseeg_npz':
   p=root/'subjects'/f'{participant}.npz'
   with np.load(p,allow_pickle=False) as z:X=z['X'].astype(np.float32,copy=False)
   row={'participant_id':participant};row.update(agg(chunks(X,128),sf));del X
  else:
   files=[root/'data'/x for x in g.crop_file.astype(str)]
   def it():
    batch=[]
    for p in files:
     if not p.is_file():raise FileNotFoundError(p)
     x=np.load(p,allow_pickle=False).astype(np.float32,copy=False);x=x-x.mean(1,keepdims=True);sd=float(x.std());x=x/(sd if sd>=1e-8 else 1.0);batch.append(x)
     if len(batch)>=32:yield np.stack(batch);batch=[]
    if batch:yield np.stack(batch)
   row={'participant_id':participant};row.update(agg(it(),sf))
  pd.DataFrame([row]).to_csv(cp,index=False);processed+=1;gc.collect();print('saved',task,participant,row['n_windows_featured'],flush=True)
 # compile if all expected checkpoints exist
 missing=[p for p,_ in todo if not (ck/f'{safe(p)}.csv').is_file()]
 if missing:
  print(f'STAGE 02 PARTIAL: {len(todo)-len(missing)}/{len(todo)} participants complete. Rerun same cell.');return
 F=pd.concat([pd.read_csv(ck/f'{safe(p)}.csv') for p,_ in todo],ignore_index=True);F.to_csv(final,index=False);done.write_text(json.dumps({'status':'COMPLETE','task':task,'participants':len(F)},indent=2));print('STAGE 02 COMPLETE',final)
if __name__=='__main__':main()
