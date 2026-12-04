import argparse,gc,json,random,time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from r04_common import *

class EEGNet(nn.Module):
 def __init__(self,C,T,K,F1=8,D=2,F2=16,dropout=.5):
  super().__init__();kern=min(64,max(16,T//2));kern+=kern%2;self.net=nn.Sequential(nn.Conv2d(1,F1,(1,kern),padding=(0,kern//2),bias=False),nn.BatchNorm2d(F1),nn.Conv2d(F1,F1*D,(C,1),groups=F1,bias=False),nn.BatchNorm2d(F1*D),nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(dropout),nn.Conv2d(F1*D,F1*D,(1,16),padding=(0,8),groups=F1*D,bias=False),nn.Conv2d(F1*D,F2,(1,1),bias=False),nn.BatchNorm2d(F2),nn.ELU(),nn.AvgPool2d((1,8)),nn.Dropout(dropout),nn.AdaptiveAvgPool2d((1,1)));self.fc=nn.Linear(F2,K)
 def forward(self,x):return self.fc(self.net(x[:,None]).flatten(1))

def now_iso():
 return datetime.now(timezone.utc).isoformat()

def atomic_json(path,obj):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8')
 tmp.replace(path)

def logmsg(log_path,msg):
 stamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
 line=f'[{stamp}] {msg}'
 print(line,flush=True)
 with Path(log_path).open('a',encoding='utf-8') as f:
  f.write(line+'\n')
  f.flush()

def heartbeat(progress_path,**kwargs):
 p=Path(progress_path)
 state={}
 if p.is_file():
  try: state=json.loads(p.read_text(encoding='utf-8'))
  except Exception: state={}
 state.update(kwargs)
 state['last_update_utc']=now_iso()
 atomic_json(p,state)

class Store:
 def __init__(self,cfg,task):
  self.task=task;self.spec=cfg['data'][task];self.root=resolve_data_root(cfg,task);self.meta=load_task_metadata(cfg,task).set_index('participant_id');self.kind=self.spec['kind']
  if self.kind=='adftd_archive':
   a=pd.read_csv(self.root/self.spec['annotation']);pid=canonical_pid_col(a);self.files={str(k):g.crop_file.astype(str).tolist() for k,g in a.groupby(pid)}
 def windows(self,pid):
  if self.kind=='aseeg_npz':
   with np.load(self.root/'subjects'/f'{pid}.npz',allow_pickle=False) as z:return z['X'].astype(np.float32)
  X=[]
  for f in self.files[str(pid)]:
   x=np.load(self.root/'data'/f,allow_pickle=False).astype(np.float32);x=x-x.mean(1,keepdims=True);sd=float(x.std());X.append(x/(sd if sd>=1e-8 else 1.0))
  return np.stack(X)
 def label(self,pid):return int(self.meta.loc[pid,'y'])

def norm(store,ids,progress_path=None,log_path=None):
 s=s2=None;n=0;total=len(ids)
 for j,pid in enumerate(ids,1):
  if log_path and (j==1 or j%5==0 or j==total):
   logmsg(log_path,f'normalization: participant {j}/{total} ({pid})')
  if progress_path:
   heartbeat(progress_path,stage='normalization',normalization_participant=j,normalization_total=total,current_participant=str(pid))
  X=store.windows(pid);a=X.transpose(1,0,2).reshape(X.shape[1],-1);s=a.sum(1) if s is None else s+a.sum(1);s2=(a*a).sum(1) if s2 is None else s2+(a*a).sum(1);n+=a.shape[1];del X,a;gc.collect()
 mu=s/n;sd=np.sqrt(np.maximum(s2/n-mu*mu,1e-8));return mu.astype(np.float32),sd.astype(np.float32)

def aug(x,rng):
 if rng.random()<.5:x=x[:,::-1].copy()
 if rng.random()<.5:x=x[rng.permutation(x.shape[0])].copy()
 if rng.random()<.5:
  ix=rng.choice(x.shape[1],size=max(1,int(round(.2*x.shape[1]))),replace=False);x=x.copy();x[:,ix]=0
 return x

def epoch_sample(store,ids,nper,mu,sd,task,seed,progress_path=None,log_path=None,epoch=None,epochs=None):
 rng=np.random.default_rng(seed);X=[];y=[];total=len(ids)
 for j,pid in enumerate(ids,1):
  if log_path and (j==1 or j%5==0 or j==total):
   logmsg(log_path,f'epoch {epoch}/{epochs}: sampling participant {j}/{total} ({pid})')
  if progress_path:
   heartbeat(progress_path,stage='epoch_sampling',epoch=epoch,epochs=epochs,sampling_participant=j,sampling_total=total,current_participant=str(pid))
  a=store.windows(pid);ix=rng.choice(len(a),size=nper,replace=len(a)<nper)
  for k in ix:
   x=a[k].copy();x=np.clip((x-mu[:,None])/sd[:,None],-12,12) if task.startswith('ASEEG_') else aug(x,rng);X.append(x);y.append(store.label(pid))
  del a;gc.collect()
 return np.stack(X).astype(np.float32),np.asarray(y,np.int64)

@torch.no_grad()
def predict(model,store,ids,mu,sd,task,device,batch,progress_path=None,log_path=None,stage_name='validation'):
 rows=[];model.eval();total=len(ids)
 for j,pid in enumerate(ids,1):
  if log_path and (j==1 or j%5==0 or j==total):
   logmsg(log_path,f'{stage_name}: participant {j}/{total} ({pid})')
  if progress_path:
   heartbeat(progress_path,stage=stage_name,predict_participant=j,predict_total=total,current_participant=str(pid))
  X=store.windows(pid)
  if task.startswith('ASEEG_'):X=np.clip((X-mu[None,:,None])/sd[None,:,None],-12,12)
  ps=[]
  for i in range(0,len(X),batch):
   xb=torch.from_numpy(X[i:i+batch]).to(device);ps.append(torch.softmax(model(xb),1).cpu().numpy());del xb
  p=np.concatenate(ps).mean(0);r={'participant_id':pid,'y':store.label(pid)}
  for k,v in enumerate(p):r[f'p{k}']=float(v)
  rows.append(r);del X,ps;gc.collect()
 return pd.DataFrame(rows)

def cleanup():
 gc.collect()
 if torch.cuda.is_available():torch.cuda.empty_cache()

def run_one(task,cfg,store,outer,inner,rep,fold,seed,out,batch,run_dir,progress_every_batches=10):
 progress_path=run_dir/'PROGRESS.json';log_path=run_dir/'progress.log'
 run_started=time.time()
 trids,teids=outer_train_test_ids(outer,rep,fold);q=inner[(inner.repeat==rep)&(inner.outer_fold==fold)&(inner.inner_fold==1)];va=q.loc[q['split']=='inner_val','participant_id'].astype(str).tolist();fit=q.loc[q['split']=='inner_train','participant_id'].astype(str).tolist()
 if set(va)&set(teids) or set(fit)&set(teids):raise RuntimeError('Leakage')

 sample=store.windows(store.meta.index[0]);C,T=sample.shape[1:];del sample;K=int(store.meta.y.max()+1);device='cuda' if torch.cuda.is_available() else 'cpu';epochs=int(cfg.get('eegnet_epochs',30));nper=int(cfg.get('eegnet_train_windows_per_participant_per_epoch',64));pb=int(cfg.get('eegnet_predict_batch_size',128))

 heartbeat(progress_path,status='RUNNING',task=task,repeat=rep,fold=fold,seed=seed,device=device,batch_size=batch,epochs=epochs,fit_participants=len(fit),val_participants=len(va),test_participants=len(teids),stage='starting',run_started_utc=now_iso())
 logmsg(log_path,f'START task={task} repeat={rep} fold={fold} seed={seed} device={device} batch={batch}')
 logmsg(log_path,f'participants: fit={len(fit)} val={len(va)} test={len(teids)} epochs={epochs}')

 npz=out/f'norm_rep{rep:02d}_fold{fold}.npz'
 if task.startswith('ASEEG_'):
  if npz.is_file():
   logmsg(log_path,f'normalization cache found: {npz}')
   z=np.load(npz);mu=z['mu'];sd=z['sd']
  else:
   logmsg(log_path,'computing training normalization')
   t0=time.time();mu,sd=norm(store,fit,progress_path,log_path);np.savez_compressed(npz,mu=mu,sd=sd)
   logmsg(log_path,f'normalization complete in {(time.time()-t0)/60:.1f} min')
 else:
  mu=sd=None
  logmsg(log_path,'ADFTD per-crop normalization: no cohort normalization stage')

 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 model=EEGNet(C,T,K).to(device);opt=torch.optim.Adam(model.parameters(),lr=5e-4,weight_decay=1e-8);sch=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.98);best=-1;state=None;bestep=None

 for ep in range(1,epochs+1):
  ep_t0=time.time()
  heartbeat(progress_path,stage='epoch_start',epoch=ep,epochs=epochs,best_val_balanced_accuracy=best,best_epoch=bestep,elapsed_minutes=(time.time()-run_started)/60)
  logmsg(log_path,f'EPOCH {ep}/{epochs} START | best_val={best:.6f} best_epoch={bestep}')

  t0=time.time()
  X,y=epoch_sample(store,fit,nper,mu,sd,task,seed+ep*1000,progress_path,log_path,ep,epochs)
  logmsg(log_path,f'epoch {ep}/{epochs}: sampling complete | X={tuple(X.shape)} | {(time.time()-t0)/60:.1f} min')

  order=np.random.default_rng(seed+ep).permutation(len(y));model.train()
  nbatches=int(np.ceil(len(order)/batch));loss_sum=0.0;loss_n=0
  train_t0=time.time()
  for bi,i in enumerate(range(0,len(order),batch),1):
   ii=order[i:i+batch];xb=torch.from_numpy(X[ii]).to(device);yb=torch.from_numpy(y[ii]).to(device);opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(xb),yb);loss.backward();opt.step()
   loss_value=float(loss.detach().cpu());loss_sum+=loss_value;loss_n+=1
   if bi==1 or bi%progress_every_batches==0 or bi==nbatches:
    avg_loss=loss_sum/max(loss_n,1)
    heartbeat(progress_path,stage='training',epoch=ep,epochs=epochs,batch=bi,batches=nbatches,average_train_loss=avg_loss,best_val_balanced_accuracy=best,best_epoch=bestep,elapsed_minutes=(time.time()-run_started)/60)
    logmsg(log_path,f'epoch {ep}/{epochs}: train batch {bi}/{nbatches} | avg_loss={avg_loss:.6f} | epoch_train={(time.time()-train_t0)/60:.1f} min')
   del xb,yb,loss
  del X,y;cleanup();sch.step()

  logmsg(log_path,f'epoch {ep}/{epochs}: validation START')
  val_t0=time.time()
  V=predict(model,store,va,mu,sd,task,device,pb,progress_path,log_path,'validation')
  P=V.p1.to_numpy() if K==2 else V[[f'p{k}' for k in range(K)]].to_numpy();sc=compute_metrics(V.y,P)['balanced_accuracy']
  improved=sc>best
  if improved:
   best=sc;bestep=ep;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  heartbeat(progress_path,stage='epoch_complete',epoch=ep,epochs=epochs,val_balanced_accuracy=float(sc),best_val_balanced_accuracy=float(best),best_epoch=bestep,epoch_minutes=(time.time()-ep_t0)/60,validation_minutes=(time.time()-val_t0)/60,elapsed_minutes=(time.time()-run_started)/60)
  logmsg(log_path,f'EPOCH {ep}/{epochs} COMPLETE | val_bal_acc={sc:.6f} | best={best:.6f} @ epoch {bestep} | epoch_time={(time.time()-ep_t0)/60:.1f} min | total={(time.time()-run_started)/60:.1f} min')
  del V,P;cleanup()

 logmsg(log_path,f'all {epochs} epochs complete; loading best epoch {bestep}')
 heartbeat(progress_path,stage='test_prediction',epoch=epochs,epochs=epochs,best_val_balanced_accuracy=float(best),best_epoch=bestep,elapsed_minutes=(time.time()-run_started)/60)
 model.load_state_dict(state);Tst=predict(model,store,teids,mu,sd,task,device,pb,progress_path,log_path,'test_prediction');P=Tst.p1.to_numpy() if K==2 else Tst[[f'p{k}' for k in range(K)]].to_numpy();met={'task':task,'repeat':rep,'fold':fold,'seed':seed,'baseline':'EEGNet_canonical','best_epoch':bestep,'val_balanced_accuracy':best,**compute_metrics(Tst.y,P)}
 heartbeat(progress_path,status='TRAINING_FINISHED_AWAITING_SAVE',stage='finished',elapsed_minutes=(time.time()-run_started)/60,best_epoch=bestep,best_val_balanced_accuracy=float(best),test_balanced_accuracy=float(met['balanced_accuracy']))
 logmsg(log_path,f'TEST COMPLETE | bal_acc={met["balanced_accuracy"]:.6f} | total={(time.time()-run_started)/60:.1f} min')
 return model,state,Tst,met

def finalize_if_complete(task,cfg,out,ck):
 expected=10*5*len(cfg.get('model_seeds',[2026,2027,2028]))
 metrics=list(ck.glob('*/metrics.json'))
 complete_dirs=[
  p.parent for p in metrics
  if (p.parent/'test_predictions.csv').is_file()
  and (p.parent/'best.pt').is_file()
 ]
 if len(complete_dirs)<expected:
  print(f'FINALIZE NOT READY: {len(complete_dirs)}/{expected} complete models.',flush=True)
  return False

 R=pd.DataFrame([json.loads((d/'metrics.json').read_text()) for d in sorted(complete_dirs)])
 R.to_csv(out/'EEGNet_fold_seed_metrics.csv',index=False)

 pd.concat(
  [pd.read_csv(d/'test_predictions.csv') for d in sorted(complete_dirs)],
  ignore_index=True
 ).to_csv(out/'EEGNet_test_participant_predictions.csv',index=False)

 R.groupby('baseline')[
  ['accuracy','balanced_accuracy','macro_f1','auroc','brier','ece','log_loss']
 ].agg(['mean','std']).to_csv(out/'EEGNet_summary.csv')

 (out/'DONE.json').write_text(
  json.dumps({'status':'COMPLETE','task':task,'models':expected},indent=2)
 )

 print('STAGE 05 COMPLETE: all 150 models compiled.',flush=True)
 return True


def finalize_if_complete(task,cfg,out,ck):
 expected=10*5*len(cfg.get('model_seeds',[2026,2027,2028]))
 metrics=list(ck.glob('*/metrics.json'))
 complete_dirs=[
  p.parent for p in metrics
  if (p.parent/'test_predictions.csv').is_file()
  and (p.parent/'best.pt').is_file()
 ]
 if len(complete_dirs)<expected:
  print(f'FINALIZE NOT READY: {len(complete_dirs)}/{expected} complete models.',flush=True)
  return False

 R=pd.DataFrame([json.loads((d/'metrics.json').read_text()) for d in sorted(complete_dirs)])
 R.to_csv(out/'EEGNet_fold_seed_metrics.csv',index=False)

 pd.concat(
  [pd.read_csv(d/'test_predictions.csv') for d in sorted(complete_dirs)],
  ignore_index=True
 ).to_csv(out/'EEGNet_test_participant_predictions.csv',index=False)

 R.groupby('baseline')[
  ['accuracy','balanced_accuracy','macro_f1','auroc','brier','ece','log_loss']
 ].agg(['mean','std']).to_csv(out/'EEGNet_summary.csv')

 (out/'DONE.json').write_text(
  json.dumps({'status':'COMPLETE','task':task,'models':expected},indent=2)
 )

 print('STAGE 05 COMPLETE: all 150 models compiled.',flush=True)
 return True


def _is_complete_run(run_dir):
 return (
  (run_dir/'metrics.json').is_file()
  and (run_dir/'test_predictions.csv').is_file()
  and (run_dir/'best.pt').is_file()
 )


def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--config',required=True)
 ap.add_argument('--task',required=True,choices=TASKS)

 ap.add_argument(
  '--repeat',
  type=int,
  choices=range(1,11),
  default=None,
  help='Optional outer repeat (1..10).'
 )
 ap.add_argument(
  '--fold',
  type=int,
  choices=range(1,6),
  default=None,
  help='Optional outer fold (1..5).'
 )
 ap.add_argument(
  '--seed',
  type=int,
  default=None,
  help='Optional model seed. Must be one of model_seeds in config.'
 )

 ap.add_argument(
  '--max-runs',
  type=int,
  default=None,
  help=(
   'Maximum NEW runs in this invocation. '
   'If repeat+fold+seed are all specified, exactly one run is selected.'
  )
 )
 ap.add_argument('--progress-every-batches',type=int,default=10)
 ap.add_argument(
  '--finalize-only',
  action='store_true',
  help='Do not train. Compile final Stage-05 CSVs after all 150 runs are complete.'
 )
 ap.add_argument(
  '--list-selected',
  action='store_true',
  help='Print selected repeat/fold/seed combinations and exit without training.'
 )
 a=ap.parse_args()

 cfg=load_config(a.config)
 task=a.task
 out=Path(cfg['output_root'])/task/'05_EEGNET'
 ck=out/'runs'
 ck.mkdir(parents=True,exist_ok=True)
 done=out/'DONE.json'

 if a.finalize_only:
  finalize_if_complete(task,cfg,out,ck)
  return

 if done.is_file():
  print('STAGE 05 ALREADY COMPLETE')
  return

 outer=load_outer(cfg,task)
 inner=load_inner(cfg,task)
 store=Store(cfg,task)
 seeds=cfg.get('model_seeds',[2026,2027,2028])

 if a.seed is not None and a.seed not in seeds:
  raise ValueError(
   f'--seed {a.seed} is not in model_seeds={seeds} from config.'
  )

 repeats=[a.repeat] if a.repeat is not None else list(range(1,11))
 folds=[a.fold] if a.fold is not None else list(range(1,6))
 selected_seeds=[a.seed] if a.seed is not None else list(seeds)

 selected=[
  (rep,fold,seed)
  for rep in repeats
  for fold in folds
  for seed in selected_seeds
 ]

 if a.list_selected:
  print(f'Selected {len(selected)} run(s):')
  for rep,fold,seed in selected:
   rd=ck/f'rep{rep:02d}_fold{fold}_seed{seed}'
   print(
    f'  repeat={rep}, fold={fold}, seed={seed} -> '
    f'{"COMPLETE" if _is_complete_run(rd) else "PENDING"}'
   )
  return

 exact_single=(
  a.repeat is not None
  and a.fold is not None
  and a.seed is not None
 )
 max_runs=1 if exact_single else a.max_runs

 total_expected=10*5*len(seeds)
 already_total=sum(
  1 for p in ck.glob('*/metrics.json')
  if _is_complete_run(p.parent)
 )
 selected_complete=sum(
  1 for rep,fold,seed in selected
  if _is_complete_run(ck/f'rep{rep:02d}_fold{fold}_seed{seed}')
 )

 print(
  f'STAGE 05 START | task={task} | selected={len(selected)} run(s) | '
  f'selected complete={selected_complete}/{len(selected)} | '
  f'total complete={already_total}/{total_expected} | '
  f'max new runs={max_runs if max_runs is not None else "unlimited"}',
  flush=True
 )
 print(f'filters: repeat={a.repeat}, fold={a.fold}, seed={a.seed}',flush=True)
 print(
  f'PyTorch={torch.__version__} | CUDA available={torch.cuda.is_available()} | '
  f'device={"cuda" if torch.cuda.is_available() else "cpu"}',
  flush=True
 )

 completed_new=0

 for rep,fold,seed in selected:
  rd=ck/f'rep{rep:02d}_fold{fold}_seed{seed}'
  mp=rd/'metrics.json'
  pp=rd/'test_predictions.csv'
  pt=rd/'best.pt'

  if _is_complete_run(rd):
   print(f'SKIP COMPLETE: repeat={rep}, fold={fold}, seed={seed}',flush=True)
   continue

  if max_runs is not None and completed_new>=max_runs:
   print(
    f'CHUNK COMPLETE: {completed_new} new run(s) finished. '
    'Rerun same command to continue remaining selected combinations.',
    flush=True
   )
   return

  rd.mkdir(parents=True,exist_ok=True)
  batch=int(cfg.get('eegnet_batch_size',64))
  attempt=0

  heartbeat(
   rd/'PROGRESS.json',
   status='QUEUED',
   task=task,
   repeat=rep,
   fold=fold,
   seed=seed,
   batch_size=batch,
   attempt=attempt,
   stage='queued'
  )
  logmsg(
   rd/'progress.log',
   f'QUEUED task={task} repeat={rep} fold={fold} seed={seed}'
  )

  while True:
   try:
    heartbeat(
     rd/'PROGRESS.json',
     status='RUNNING',
     attempt=attempt+1,
     batch_size=batch,
     stage='launching'
    )
    model,state,Tst,met=run_one(
     task,cfg,store,outer,inner,
     rep,fold,seed,
     out,batch,rd,
     a.progress_every_batches
    )
    break
   except RuntimeError as e:
    if 'out of memory' in str(e).lower() and batch>16:
     cleanup()
     batch=max(16,batch//2)
     attempt+=1
     logmsg(
      rd/'progress.log',
      f'CUDA OOM - retrying same run from start with batch={batch}'
     )
     heartbeat(
      rd/'PROGRESS.json',
      status='RETRY_AFTER_CUDA_OOM',
      attempt=attempt+1,
      batch_size=batch,
      stage='retrying'
     )
     continue

    heartbeat(
     rd/'PROGRESS.json',
     status='FAILED',
     stage='failed',
     error=str(e)
    )
    logmsg(
     rd/'progress.log',
     f'FAILED: {type(e).__name__}: {e}'
    )
    raise

  met['effective_batch_size']=batch
  mp.write_text(json.dumps(met,indent=2))

  Tst['task']=task
  Tst['repeat']=rep
  Tst['fold']=fold
  Tst['seed']=seed
  Tst['baseline']='EEGNet_canonical'
  Tst.to_csv(pp,index=False)

  torch.save(
   {
    'model':state,
    'best_epoch':met['best_epoch'],
    'effective_batch_size':batch
   },
   pt
  )

  heartbeat(
   rd/'PROGRESS.json',
   status='COMPLETE',
   stage='saved',
   metrics_file=str(mp),
   predictions_file=str(pp),
   checkpoint_file=str(pt),
   effective_batch_size=batch
  )
  logmsg(rd/'progress.log',f'SAVED COMPLETE RUN -> {rd}')

  del model,state,Tst
  cleanup()
  completed_new+=1

  print(
   f'COMPLETE: repeat={rep}, fold={fold}, seed={seed} | '
   f'new runs this invocation={completed_new}',
   flush=True
  )

 if a.repeat is not None and a.fold is not None:
  fold_dirs=[
   ck/f'rep{a.repeat:02d}_fold{a.fold}_seed{s}'
   for s in seeds
  ]
  if all(_is_complete_run(d) for d in fold_dirs):
   marker=out/f'REPEAT_{a.repeat:02d}_FOLD_{a.fold}_DONE.json'
   marker.write_text(
    json.dumps(
     {
      'status':'COMPLETE',
      'task':task,
      'repeat':a.repeat,
      'fold':a.fold,
      'models':len(seeds),
      'seeds':seeds
     },
     indent=2
    )
   )
   print(
    f'REPEAT {a.repeat} / FOLD {a.fold} COMPLETE: '
    f'{len(seeds)}/{len(seeds)} seeds.',
    flush=True
   )

 if a.repeat is not None:
  repeat_dirs=[
   ck/f'rep{a.repeat:02d}_fold{fold}_seed{seed}'
   for fold in range(1,6)
   for seed in seeds
  ]
  if all(_is_complete_run(d) for d in repeat_dirs):
   marker=out/f'REPEAT_{a.repeat:02d}_DONE.json'
   marker.write_text(
    json.dumps(
     {
      'status':'COMPLETE',
      'task':task,
      'repeat':a.repeat,
      'models':5*len(seeds)
     },
     indent=2
    )
   )
   print(f'REPEAT {a.repeat} COMPLETE: {5*len(seeds)} models.',flush=True)

 selected_remaining=[
  (rep,fold,seed)
  for rep,fold,seed in selected
  if not _is_complete_run(ck/f'rep{rep:02d}_fold{fold}_seed{seed}')
 ]

 if selected_remaining:
  print(
   f'SELECTION PARTIAL: {len(selected)-len(selected_remaining)}/{len(selected)} '
   f'selected runs complete. Rerun same filters to continue.',
   flush=True
  )
 else:
  print(
   f'SELECTION COMPLETE: all {len(selected)} selected run(s) are complete.',
   flush=True
  )

 finalize_if_complete(task,cfg,out,ck)


if __name__=='__main__':
 main()
