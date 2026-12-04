"""R09 independent P1/P2/P3 jobs: participant-disjoint, validation-only selection, resumable."""
from __future__ import annotations
import argparse, os, time, json, math, random
from pathlib import Path
import numpy as np
import pandas as pd
from r09_core import *

def within_test_ids(cfg,ds,p,rep,fold):
 # Prefer exact published R02 split rather than introducing new splits.
 sp=Path(cfg['r02_splits_root'])/(ds+'_outer_10x5.csv')
 if sp.is_file():
  z=pd.read_csv(sp)
  required={'participant_id','repeat','outer_fold','split'}
  if not required.issubset(z):raise ValueError(f'Bad R02 split format: {sp}')
  q=z[(z.repeat==int(rep))&(z.outer_fold==int(fold))]
  test=set(q.loc[q.split.eq('outer_test'),'participant_id'].astype(str))
  all_ids=set(p.participant_id.astype(str))
  if set(q.participant_id.astype(str))!=all_ids or not test or not test.issubset(all_ids):
   raise RuntimeError(f'R02 split participant mismatch {ds} rep={rep} fold={fold}')
  return sorted(all_ids-test),sorted(test),'R02_predefined_outer_10x5'
 splits=make_outer_split(p,rep,int(cfg['training']['outer_folds']))
 a,b=splits[fold-1]
 return a,b,'NEW_REPEATED_FOLD_EXTERNAL'

def assemble(cfg,job):
 fam=job['family'];src=job['sources'].split(';');target=job['target']
 channels=job['channels'].split(',')
 p=participants(cfg);seed=int(job['seed']);stage=job['stage']
 if stage=='P1_WITHIN':
  source=src[0];dp=p[p.dataset_id.eq(source)]
  xtr,xte,provenance=within_test_ids(cfg,source,dp,int(job['repeat']),int(job['fold']))
  src_ids=[(source,s) for s in xtr];te_ids=[(source,s) for s in xte]
 elif stage in ('P2_PAIRWISE','P3_POOLED_LODO'):
  for s in src:check_independence(cfg,s,target)
  if len(src)>1:
   r=read_registry(cfg).set_index('dataset_id');groups=[r.loc[s,'independence_group'] for s in src]
   if len(groups)!=len(set(groups)):raise RuntimeError('Pooled sources share origin / dataset identity')
  src_ids=[(ds,sid) for ds in src for sid in p.loc[p.dataset_id.eq(ds),'participant_id'].tolist()]
  te_ids=[(target,sid) for sid in p.loc[p.dataset_id.eq(target),'participant_id'].tolist()]
  provenance='external_source_only_validation'
 else:raise ValueError(stage)
 if not src_ids or not te_ids:raise RuntimeError('Empty train or held-out participant group')
 if set(src_ids)&set(te_ids):raise RuntimeError('Participant leakage: training/test overlap')
 srcp=p[p.apply(lambda r:(r.dataset_id,r.participant_id) in set(src_ids),axis=1)].copy()
 # Make unique compound participant IDs for cross-cohort validation split.
 srcp['compound_id']=srcp.dataset_id+'|'+srcp.participant_id
 # split_train_val uses participant_id, here temporarily replace with unique compound IDs.
 sp=srcp.drop(columns='participant_id').rename(columns={'compound_id':'participant_id'})
 ta,va=split_train_val(sp,sp.participant_id.tolist(),hseed(stage,src,target,seed,job['repeat'],job['fold']))
 def decode(ids):return [tuple(x.split('|',1)) for x in ids]
 train_ids=decode(ta);val_ids=decode(va)
 if set(train_ids)&set(val_ids) or set(val_ids)&set(te_ids) or set(train_ids)&set(te_ids):raise RuntimeError('Participant split leakage')
 meta=p.set_index(['dataset_id','participant_id'])
 return channels,train_ids,val_ids,te_ids,meta,provenance

def model_device(cfg,device):
 import torch
 if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
 if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
 return torch.device(device)

def cached_dataset(cfg,ids,channels,folder):
 a={}
 for i,(ds,sid) in enumerate(ids,1):
  a[(ds,sid)]=load_bag(cfg,ds,sid,channels)
  if i==1 or i%20==0 or i==len(ids):
   log(folder,f'loading bags {i}/{len(ids)} participants',stage='loading',participants_loaded=i)
 return a

def training_job(cfg,job,folder,device):
 import torch
 import torch.nn.functional as F
 stage=job['stage'];ch,train_ids,val_ids,test_ids,meta,splitprov=assemble(cfg,job)
 if stage!='P1_WITHIN':
  for s in job['sources'].split(';'):
   check_independence(cfg,s,job['target'])
 seed=int(job['seed']);seed_all(seed);traincfg=cfg['training'];epochs=int(traincfg['epochs']);batch=int(traincfg['batch_size']);draws=int(traincfg['windows_per_participant_per_epoch']);nclass=2
 cache=cached_dataset(cfg,sorted(set(train_ids+val_ids+test_ids)),ch,folder)
 # Participant-balanced normalization computed from train only.
 nkey=folder/'train_only_norm.npz'
 if nkey.is_file():
  with np.load(nkey,allow_pickle=False) as z:mu=z['mean'];sd=z['std']
 else:
  sums=np.zeros(len(ch),np.float64);sq=np.zeros(len(ch),np.float64);counts=0
  for ds,sid in train_ids:
   x=cache[(ds,sid)];ix=np.linspace(0,len(x)-1,min(len(x),draws)).astype(int)
   z=x[ix].astype(np.float64)
   sums+=z.sum((0,2));sq+=(z*z).sum((0,2));counts+=len(ix)*z.shape[2]
  mu=(sums/counts).astype(np.float32);sd=np.sqrt(np.maximum(sq/counts-(sums/counts)**2,1e-8)).astype(np.float32)
  np.savez(nkey,mean=mu,std=sd,normalization='train_only_channel_zscore',train_participants=len(train_ids))
 if not np.isfinite(mu).all() or not np.isfinite(sd).all() or (sd<=0).any():raise RuntimeError('Invalid training normalization')
 def norm(x):return np.clip((x-mu[None,:,None])/sd[None,:,None],-float(cfg['harmonize']['clip_z']),float(cfg['harmonize']['clip_z'])).astype(np.float32)
 labels=FAMILIES[job['family']]
 def evaluation(ids,label):
  model.eval();rr=[];n=len(ids)
  for ix,(ds,sid) in enumerate(ids,1):
   z=norm(cache[(ds,sid)])
   maxw=int(traincfg['validation_windows_per_participant'])
   if len(z)>maxw:z=z[np.linspace(0,len(z)-1,maxw).round().astype(int)]
   out=[]
   with torch.no_grad():
    for j in range(0,len(z),batch):
     xx=torch.as_tensor(np.ascontiguousarray(z[j:j+batch]),device=device)
     out.append(torch.softmax(model(xx),dim=1)[:,1].cpu().numpy())
   p=float(np.concatenate(out).mean())
   rr.append({'dataset_id':ds,'participant_id':sid,'y_true':labels[str(meta.loc[(ds,sid),'diagnosis'])],'p1':p,'n_windows':len(z)})
   if ix==1 or ix%10==0 or ix==n:log(folder,f'{label} prediction {ix}/{n}',stage=label,participants_scored=ix,participants_total=n)
  return pd.DataFrame(rr)
 model=load_repo_model(cfg,len(ch),2,device)
 opt=torch.optim.Adam(model.parameters(),lr=float(traincfg['learning_rate']),weight_decay=float(traincfg['weight_decay']))
 sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=float(traincfg['scheduler_gamma']))
 resfile=folder/'resume_state.pt';bestfile=folder/'best_val.pt';hist=[];best=-1;bestep=0;start=1
 if resfile.exists():
  state=torch.load(resfile,map_location='cpu',weights_only=False)
  model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler']);hist=state['history'];best=float(state['best']);bestep=int(state['best_epoch']);start=int(state['epoch'])+1
  torch.set_rng_state(state['torch_rng'])
  if torch.cuda.is_available() and state.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
  log(folder,f'RESUMED at epoch {start}/{epochs}',stage='resumed',epoch=start,epochs=epochs)
 t0=time.monotonic()
 for ep in range(start,epochs+1):
  model.train();batches=[];prng=np.random.default_rng(hseed('r09_draws',job['job_id'],ep))
  for ds,sid in train_ids:
   x=cache[(ds,sid)];take=prng.choice(len(x),size=draws,replace=len(x)<draws)
   batches.extend((ds,sid,int(j)) for j in take)
  prng.shuffle(batches);n_batches=math.ceil(len(batches)/batch);running=0;nseen=0
  log(folder,f'EPOCH {ep}/{epochs} START ({n_batches} batches)',status='RUNNING',stage='train',epoch=ep,epochs=epochs,batch=0,batches=n_batches)
  for bi,starti in enumerate(range(0,len(batches),batch),1):
   subset=batches[starti:starti+batch]
   X=np.stack([cache[(ds,sid)][idx] for ds,sid,idx in subset])
   Y=np.asarray([labels[str(meta.loc[(ds,sid),'diagnosis'])] for ds,sid,idx in subset],dtype=np.int64)
   x=torch.as_tensor(np.ascontiguousarray(norm(X)),device=device);y=torch.as_tensor(Y,device=device)
   opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x),y);loss.backward();opt.step()
   running+=float(loss.item())*len(Y);nseen+=len(Y)
   if bi==1 or bi%int(traincfg['log_every_batches'])==0 or bi==n_batches:
    log(folder,f'epoch {ep}/{epochs} batch {bi}/{n_batches} avg_loss={running/nseen:.5f}',stage='train',epoch=ep,epochs=epochs,batch=bi,batches=n_batches,average_loss=running/nseen,elapsed_minutes=(time.monotonic()-t0)/60)
  sched.step();log(folder,f'EPOCH {ep}: validation starting',stage='validation',epoch=ep)
  v=evaluation(val_ids,'validation');scores=group_metrics(v);valscore=float(scores['balanced_accuracy'])
  if valscore>best+1e-12:
   best=valscore;bestep=ep
   tmp=bestfile.with_name(bestfile.name+'.tmp')
   torch.save({'model':model.state_dict(),'epoch':ep,'source_sha256':sha256(Path(cfg['official_repo'])/'src'/'model.py'),'validation_bacc':best},tmp);tmp.replace(bestfile)
  hist.append({'epoch':ep,'train_loss':running/max(nseen,1),'validation_balanced_accuracy':valscore,'best_val_balanced_accuracy':best,'best_epoch':bestep});pd.DataFrame(hist).to_csv(folder/'training_history.csv',index=False)
  state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'history':hist,'best':best,'best_epoch':bestep,'epoch':ep,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
  tmp=resfile.with_name(resfile.name+'.tmp');torch.save(state,tmp);tmp.replace(resfile)
  log(folder,f'EPOCH {ep}/{epochs} END val_BAcc={valscore:.4f} BEST={best:.4f} best_epoch={bestep}',stage='epoch_complete',epoch=ep,epochs=epochs,best_epoch=bestep,best_validation_bacc=best,elapsed_minutes=(time.monotonic()-t0)/60)
 if not bestfile.exists():raise RuntimeError('No best checkpoint found after training')
 final=torch.load(bestfile,map_location='cpu',weights_only=True);model.load_state_dict(final['model'],strict=True)
 # External target evaluated only after validation-only checkpoint selection. No target labels used earlier.
 log(folder,'BEST CHECKPOINT LOADED; sealed target prediction starting',stage='test',best_epoch=bestep)
 t=evaluation(test_ids,'test')
 if len(t)!=len(test_ids) or t[['dataset_id','participant_id']].duplicated().any():raise RuntimeError('Test prediction participant mismatch')
 t.to_csv(folder/'test_predictions.csv',index=False)
 metrics=group_metrics(t)
 result={'status':'COMPLETE','stage':stage,'job_id':int(job['job_id']),'sources':job['sources'],'target':job['target'],'family':job['family'],'repeat':int(job['repeat']),'fold':int(job['fold']),'seed':seed,'n_train':len(train_ids),'n_val':len(val_ids),'n_test':len(test_ids),'channels':ch,'official_source_sha256':sha256(Path(cfg['official_repo'])/'src'/'model.py'),'selection':'validation_balanced_accuracy','best_epoch':bestep,'split_provenance':splitprov,'test_used_for_selection':False,'evaluation':metrics,'test_participant_count':len(t),'elapsed_minutes':(time.monotonic()-t0)/60,'data_registry_sha256':sha256(cfg['registry_csv']),'data_manifest_sha256':sha256(cfg['raw_manifest_csv'])}
 write_json(folder/'run_metrics.json',result)
 log(folder,'RUN COMPLETE',status='COMPLETE',stage='done',best_epoch=bestep,metrics=metrics)
 resfile.unlink(missing_ok=True)

def site_probe(cfg,job,folder):
 from sklearn.model_selection import StratifiedKFold
 from sklearn.pipeline import make_pipeline
 from sklearn.preprocessing import StandardScaler
 from sklearn.linear_model import LogisticRegression
 from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix
 src=job['sources'].split(';');channels=job['channels'].split(',')
 people=participants(cfg);rows=[]
 for ds in src:
  p=people[people.dataset_id.eq(ds)]
  for i,sid in enumerate(p.participant_id,1):
   X=load_bag(cfg,ds,sid,channels)
   take=np.linspace(0,len(X)-1,min(len(X),int(cfg['site_probe']['max_windows']))).astype(int)
   fft=np.abs(np.fft.rfft(X[take],axis=-1))**2
   freq=np.fft.rfftfreq(X.shape[-1],1/128)
   feat=[]
   total=fft[:,:,((freq>=1)&(freq<45))].sum(axis=(0,2))
   for lo,hi in [(1,4),(4,8),(8,13),(13,30),(30,45)]:
    power=fft[:,:,((freq>=lo)&(freq<hi))].sum(axis=(0,2))
    relative=power/np.maximum(total,1e-12)
    feat.extend(np.log(np.maximum(relative,1e-8)).tolist())
   rows.append({'dataset_id':ds,'participant_id':sid,'label':ds,'features':feat})
   if i==1 or i%20==0 or i==len(p):log(folder,f'site features {ds} {i}/{len(p)}',stage='features')
 y=np.asarray([r['label'] for r in rows]);X=np.asarray([r['features'] for r in rows],float)
 if pd.Series(y).value_counts().min()<5:raise RuntimeError('Site probe requires at least 5 participants per cohort')
 k=5;cv=StratifiedKFold(k,shuffle=True,random_state=12931)
 out=[]
 for fold,(tr,te) in enumerate(cv.split(X,y),1):
  model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced'))
  model.fit(X[tr],y[tr]);pred=model.predict(X[te]);p=model.predict_proba(X[te]);names=list(model.classes_)
  for i,prob,label in zip(te,p,pred):
   item={'dataset_id':rows[i]['dataset_id'],'participant_id':rows[i]['participant_id'],'site_true':y[i],'site_pred':label,'fold':fold}
   for name,value in zip(names,prob):item['p_'+name]=float(value)
   out.append(item)
  log(folder,f'site probe fold {fold}/5',stage='site_probe',fold=fold)
 d=pd.DataFrame(out);d.to_csv(folder/'test_predictions.csv',index=False)
 metrics={'status':'COMPLETE','stage':job['stage'],'job_id':int(job['job_id']),'family':job['family'],'sites':sorted(set(y)),'n':len(y),'accuracy':float(accuracy_score(d.site_true,d.site_pred)),'balanced_accuracy':float(balanced_accuracy_score(d.site_true,d.site_pred)),'chance_balanced_accuracy':1/len(set(y)),'majority_chance_accuracy':float(pd.Series(y).value_counts().max()/len(y)),'confusion':confusion_matrix(d.site_true,d.site_pred,labels=sorted(set(y))).tolist(),'note':'Site identity is a confound probe; not evidence of clinical performance'}
 write_json(folder/'run_metrics.json',metrics);log(folder,'SITE PROBE COMPLETE',status='COMPLETE',stage='done')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--job-id',type=int,required=True);ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');args=ap.parse_args()
 cfg=load_cfg(args.config);jobsfile=Path(cfg['output_root'])/'01_JOBS'/'R09_ASSIGNMENTS.csv';table=pd.read_csv(jobsfile).fillna('')
 row=table.loc[table.job_id.eq(args.job_id)]
 if len(row)!=1:raise ValueError(f'Unknown job-id {args.job_id}; see {jobsfile}')
 job=row.iloc[0].to_dict()
 folder=Path(cfg['output_root'])/'02_RUNS'/job['stage']/f'job{args.job_id:05d}'
 done=folder/'run_metrics.json'
 if done.exists():
  j=json.loads(done.read_text());
  if j.get('status')=='COMPLETE':
   # Never mistake an earlier job with the same numeric ID for the current one.
   for field in ('stage','sources','target','family'):
    if field in j and str(j[field])!=str(job[field]):raise RuntimeError(f'Existing COMPLETE output belongs to DIFFERENT task: {folder} field={field}. Job matrix was likely renumbered.')
   if 'job_id' in j and int(j['job_id'])!=int(args.job_id):raise RuntimeError('Existing COMPLETE job_id mismatch: '+str(folder))
   print('ALREADY COMPLETE',folder);return
 log(folder,f'JOB {args.job_id} START {job["stage"]} sources={job["sources"]} target={job["target"]}',status='RUNNING',stage='start',job_id=args.job_id)
 if job['stage']=='P3_SITE_PROBE':site_probe(cfg,job,folder)
 else:training_job(cfg,job,folder,model_device(cfg,args.device))
if __name__=='__main__':main()
