"""REVIEW-NESTED: FAIR MTDNet vs EEGNet, 500-Hz shuffle and sex-balanced retraining.

Input manifest CSV columns task,participant_id,label,sex,path; path must be an
existing NPZ with X=(n_windows,n_channels,n_time) and fs scalar. No copies.

Task definitions must have consistent class mapping, channel order, fs and
window length. User supplies `--official-repo` verified checkout for MTDNet.

Modes:
  fair: identical 30-candidate/4-inner-fold tuning budgets for MTDNet/EEGNet.
  shuffle500: same 500-Hz ADFTD folds, compare shuffle_on / shuffle_off.
  sexmatched: sample balanced sex x diagnosis in TRAIN only; evaluate all TEST.

One job per outer repeat, fold, seed, model+arm, safe to distribute jobs.
IMPORTANT: computationally expensive; use --list-jobs then --job-id N.
No claim of a pre-run outcome. Never uses outer test for tuning.
"""
import argparse,hashlib,importlib.util,json,random,sys,time
from pathlib import Path
import numpy as np,pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,accuracy_score

class EEGNet(nn.Module):
    """EEGNet-inspired depthwise separable model with fs/2 kernel, adaptive output."""
    def __init__(self,channels,fs,classes=2,F1=8,D=2,dropout=.25):
        super().__init__();F2=F1*D;k=max(3,int(fs//2));k+=1-(k%2)
        self.first=nn.Sequential(nn.Conv2d(1,F1,(1,k),padding=(0,k//2),bias=False),nn.BatchNorm2d(F1),
                                 nn.Conv2d(F1,F2,(channels,1),groups=F1,bias=False),nn.BatchNorm2d(F2),nn.ELU(),
                                 nn.AvgPool2d((1,4)),nn.Dropout(dropout),
                                 nn.Conv2d(F2,F2,(1,16),padding=(0,8),groups=F2,bias=False),
                                 nn.Conv2d(F2,F2,(1,1),bias=False),nn.BatchNorm2d(F2),nn.ELU(),
                                 nn.AvgPool2d((1,8)),nn.Dropout(dropout),nn.AdaptiveAvgPool2d((1,1)))
        self.cls=nn.Linear(F2,classes)
    def forward(self,x):return self.cls(self.first(x[:,None]).flatten(1))

def official_model(repo,channels,classes,h):
    if not repo:raise ValueError('MTDNet requires --official-repo pointing to verified clone')
    source=Path(repo)/'src'/'model.py'
    if not source.is_file():raise FileNotFoundError(source)
    if str(source.parent) not in sys.path:sys.path.insert(0,str(source.parent))
    name='model_official_review';spec=importlib.util.spec_from_file_location(name,source)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod.RNN_EEG(in_nch=channels,first_layer_ch=int(h['first_layer_ch']),
                       lstm_nch=int(h['lstm_nch']),post_lin_weights=list(h['post_lin_weights']),out_nch=classes)

def setseed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def load_bags(manifest, fallback_fs=None):
    data={};meta={};nc=None;fs=None;num=None
    for r in manifest.itertuples(index=False):
        path=Path(r.path)
        if not path.is_file():raise FileNotFoundError(path)
        if path.suffix.lower() in ('.edf','.fif','.set'):
            try:import mne
            except ImportError:raise RuntimeError('Install mne for .edf/.fif/.set source files')
            if path.suffix.lower()=='.edf':raw=mne.io.read_raw_edf(path,preload=True,verbose='ERROR')
            elif path.suffix.lower()=='.fif':raw=mne.io.read_raw_fif(path,preload=True,verbose='ERROR')
            else:raw=mne.io.read_raw_eeglab(path,preload=True,verbose='ERROR')
            raw.pick_types(eeg=True,exclude='bads')
            hz=int(raw.info['sfreq'])
            continuous=raw.get_data().astype(np.float32)*1e6
            count=int(continuous.shape[1]//hz)
            if count<1:raise ValueError(f'No full 1-second windows in {path}')
            # This is the non-overlapping original derivative reference analysis.
            x=np.transpose(continuous[:,:count*hz].reshape(continuous.shape[0],count,hz),(1,0,2)).copy()
            del continuous,raw
        else:
            with np.load(path,allow_pickle=False) as z:
                x=np.asarray(z['X'],np.float32)
                hz=int(np.array(z['fs']).item()) if 'fs' in z else int(fallback_fs) if fallback_fs else 0
                if hz<=0:raise ValueError(str(path)+' has no fs and config contains no sampling_rate')
        if x.ndim!=3 or x.shape[0]<1:raise ValueError(f'{path}: expected windows x channels x time')
        if nc is None:nc=x.shape[1];fs=hz;num=x.shape[2]
        if x.shape[1:]!=(nc,num) or hz!=fs:raise ValueError('Incompatible channel/sampling dimensions: '+str(path))
        if num!=hz:raise ValueError('Only exactly 1-second original windows are supported: '+str(path))
        data[str(r.participant_id)]=x
        meta[str(r.participant_id)]={'label':int(r.label),'sex':str(r.sex)}
    return data,meta,nc,fs

def splits(m,n_splits,seed):
    if len(m)<n_splits*2:raise ValueError('Too few participants for requested folds')
    y=m.label.astype(int).astype(str);joint=y+'_'+m.sex.fillna('unknown').astype(str)
    target=joint if joint.value_counts().min()>=n_splits else y
    if target.value_counts().min()<n_splits:raise ValueError('Diagnosis class cannot support requested fold count')
    return [(m.iloc[a].participant_id.astype(str).tolist(),m.iloc[b].participant_id.astype(str).tolist())
            for a,b in StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed).split(m,target)]

def train_only_norm(bags,train_ids,mode,limit=100):
    if mode=='crop':return None
    sampled=[bags[s][:min(limit,len(bags[s]))] for s in train_ids]
    x=np.concatenate(sampled)
    return (x.mean(axis=(0,2),keepdims=True),x.std(axis=(0,2),keepdims=True).clip(1e-5))

def prepare(x,norm):
    x=x.copy()
    if norm is None:
        x=x-x.mean(axis=2,keepdims=True)
        x=x/x.std(axis=(1,2),keepdims=True).clip(1e-5)
    else:
        m,s=norm;x=np.clip((x-m)/s,-12,12)
    return np.ascontiguousarray(x,np.float32)

def augment(x,rng,kind='none',p=.5):
    z=x.copy()
    if kind=='shuffle_on':
        for i in np.flatnonzero(rng.random(len(z))<p):z[i]=z[i,rng.permutation(z.shape[1]),:]
    return z

def construct(model,nc,fs,classes,h,repo,device):
    if model=='MTDNet':return official_model(repo,nc,classes,h).to(device)
    return EEGNet(nc,fs,classes,F1=int(h['F1']),D=int(h['D']),dropout=float(h['dropout'])).to(device)

def infer(model,bags,ids,norm,device,batch=64):
    model.eval();rows=[]
    with torch.no_grad():
        for sid in ids:
            x=prepare(bags[sid],norm)
            probs=[]
            for i in range(0,len(x),batch):
                zz=torch.from_numpy(x[i:i+batch]).to(device)
                probs.append(torch.softmax(model(zz),dim=1).cpu().numpy())
            rows.append(np.concatenate(probs).mean(axis=0))
    return np.asarray(rows)

def bacc(y,prob):return balanced_accuracy_score(y,np.argmax(prob,axis=1))

def fit(bags,meta,train_ids,val_ids,nc,fs,classes,modelname,h,repo,device,seed,
        epoch_limit,balanced=False,arm='none',batch=64):
    """Fit one model; best validation only if val_ids nonempty; seed controlled."""
    setseed(seed);rng=np.random.default_rng(seed+123);network=construct(modelname,nc,fs,classes,h,repo,device)
    norm=train_only_norm(bags,train_ids,'crop' if fs==500 else 'fold')
    opt=torch.optim.Adam(network.parameters(),lr=float(h['lr']),weight_decay=float(h['wd']))
    # Refit may use all outer-train participants; no validation/early stopping there.
    best=-1;state=None;bestep=epoch_limit
    for epoch in range(1,epoch_limit+1):
        network.train();order=[]
        ids=list(train_ids)
        if balanced:
            groups={}
            for sid in ids:groups.setdefault((meta[sid]['label'],meta[sid]['sex']),[]).append(sid)
            if len(groups)<4:raise ValueError('Sex-matched training needs 2 diagnoses x 2 valid sexes')
            m=min(map(len,groups.values()));ids=[sid for g in groups.values() for sid in rng.choice(g,m,replace=False)]
        for sid in ids:
            x=bags[sid];selection=rng.choice(len(x),size=min(64,len(x)),replace=len(x)<64)
            for a in selection:order.append((sid,int(a)))
        rng.shuffle(order)
        for st in range(0,len(order),batch):
            subset=order[st:st+batch]
            xx=np.stack([bags[s][j] for s,j in subset])
            # Canonical crop transform first; augmentation train-only after normalisation.
            xx=augment(prepare(xx,norm),rng,arm)
            yy=np.array([meta[s]['label'] for s,j in subset],dtype=np.int64)
            if len(np.unique(yy))<2 and len(subset)<batch:pass
            inp=torch.from_numpy(xx).to(device);target=torch.from_numpy(yy).to(device)
            opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(network(inp),target);loss.backward();opt.step()
        if val_ids:
            p=infer(network,bags,val_ids,norm,device,batch)
            yy=np.array([meta[x]['label'] for x in val_ids])
            sc=bacc(yy,p)
            if sc>best:
                best=sc;bestep=epoch;state={k:v.detach().cpu().clone() for k,v in network.state_dict().items()}
    if val_ids and state is not None:network.load_state_dict(state)
    return network,norm,bestep,best

def candidates(model,fs,n):
    rng=np.random.default_rng(123456)
    values=[]
    for _ in range(n):
        base={'lr':float(rng.choice([1e-4,3e-4,1e-3])),'wd':float(rng.choice([0.,1e-4,1e-3]))}
        if model=='MTDNet':base.update({'first_layer_ch':int(rng.choice([32,64,96])), 'lstm_nch':int(rng.choice([16,32,64])),'post_lin_weights':[16]})
        else:base.update({'F1':int(rng.choice([4,8,16])),'D':int(rng.choice([1,2])),'dropout':float(rng.choice([.2,.35,.5]))})
        values.append(base)
    return values

def job_list(m,cfg):
    out=[];task=str(cfg['task']);mode=str(cfg['mode']);models=['MTDNet','EEGNet'] if mode=='fair' else ['MTDNet']
    arms=['shuffle_on','none'] if mode=='shuffle500' else ['none']
    for rep in range(1,int(cfg['repeats'])+1):
        outer=splits(m,int(cfg['outer_folds']),2026000+rep)
        for fold,(tr,te) in enumerate(outer,1):
            for seed in cfg['seeds']:
                for model in models:
                    for arm in arms:
                        out.append({'job_id':len(out)+1,'task':task,'mode':mode,'repeat':rep,'fold':fold,'seed':seed,'model':model,'arm':arm,'train_ids':tr,'test_ids':te})
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--job-id',type=int,default=None);parser.add_argument('--list-jobs',action='store_true');parser.add_argument('--device',default='auto');a=parser.parse_args()
    cfg=json.loads(a.config.read_text());task=cfg['task'];mode=cfg['mode']
    if mode not in ('fair','shuffle500','sexmatched'):raise ValueError('mode fair/shuffle500/sexmatched')
    m=pd.read_csv(cfg['manifest'],dtype={'participant_id':str});m=m[m.task.eq(task)].sort_values('participant_id').reset_index(drop=True)
    req={'participant_id','label','sex','path'}
    if not req.issubset(m):raise ValueError('Missing columns '+str(req-set(m.columns)))
    if m.participant_id.duplicated().any():raise ValueError('Duplicate IDs in task')
    if m.label.isna().any():raise ValueError('Unverified class label missing')
    m['label']=m.label.astype(int)
    if set(m.label)!=set(range(m.label.nunique())):raise ValueError('Use contiguous integer class labels 0,...,K-1')
    jobs=job_list(m,cfg);out=Path(cfg['output_root']);out.mkdir(parents=True,exist_ok=True)
    if a.list_jobs:
        summary=[{k:v for k,v in j.items() if not k.endswith('_ids')} for j in jobs]
        pd.DataFrame(summary).to_csv(out/'JOB_ASSIGNMENTS.csv',index=False)
        print('JOBS',len(jobs),'\n',pd.DataFrame(summary).head(12).to_string(index=False));return
    if a.job_id is None or not 1<=a.job_id<=len(jobs):raise ValueError('Use --job-id 1..{}'.format(len(jobs)))
    job=jobs[a.job_id-1];dst=out/f'job{job["job_id"]:05d}';dst.mkdir(parents=True,exist_ok=True)
    mark=dst/'DONE.json'
    signature=hashlib.sha256(a.config.read_bytes()).hexdigest()
    if mark.exists():
        status=json.loads(mark.read_text())
        if status['config_sha256'] !=signature:raise RuntimeError('Source config changed; refusing unsafe resume')
        print('ALREADY COMPLETE',dst);return
    data,meta,nc,fs=load_bags(m,cfg.get('sampling_rate'))
    if mode=='shuffle500' and (fs!=500 or task!='ADFTD_BINARY'):raise RuntimeError('shuffle500 only ADFTD_BINARY with 500Hz original derivative inputs')
    ids=set(data)
    if set(job['train_ids']) & set(job['test_ids']) or set(job['train_ids']+job['test_ids'])!=ids:raise RuntimeError('Participant leakage or omitted subjects in fold')
    dev=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    train_ids=job['train_ids'];test_ids=job['test_ids'];seed=int(job['seed']);modelname=job['model'];arm=job['arm'];k=int(m.label.nunique())
    if mode=='fair':
        inner=splits(m[m.participant_id.isin(train_ids)].reset_index(drop=True),int(cfg['inner_folds']),seed+job['fold'])
        # Fair candidate count and identical inner folds for BOTH models.
        tuned=[]
        for i,h in enumerate(candidates(modelname,fs,int(cfg['candidates']))):
            metrics=[];eps=[]
            for idx,(tr,va) in enumerate(inner):
                net,norm,ep,score=fit(data,meta,tr,va,nc,fs,k,modelname,h,cfg.get('official_repo'),dev,seed+idx,int(cfg['epochs']),False,'none',int(cfg['batch_size']))
                metrics.append(score);eps.append(ep)
                del net
            tuned.append((float(np.mean(metrics)),i,h,int(np.median(eps))))
            print('candidate',i+1,'/',cfg['candidates'],'BAcc',round(tuned[-1][0],5),flush=True)
        best=max(tuned,key=lambda x:(x[0],-x[1]));h=best[2];refit_epochs=max(1,best[3]);n_search=int(cfg['candidates']);search_mean=best[0]
    else:
        h={'lr':float(cfg.get('lr',.001)),'wd':float(cfg.get('weight_decay',1e-4)),'first_layer_ch':int(cfg.get('first_layer_ch',64)), 'lstm_nch':int(cfg.get('lstm_nch',32)),'post_lin_weights':[16]}
        refit_epochs=int(cfg['epochs']);n_search=0;search_mean=None
    net,norm,ep,score=fit(data,meta,train_ids,[],nc,fs,k,modelname,h,cfg.get('official_repo'),dev,seed,refit_epochs,mode=='sexmatched',arm,int(cfg['batch_size']))
    probs=infer(net,data,test_ids,norm,dev,int(cfg['batch_size']))
    records=[]
    for sid,p in zip(test_ids,probs):
        row={'task':task,'repeat':job['repeat'],'fold':job['fold'],'seed':seed,'participant_id':sid,'y_true':meta[sid]['label'],'model':modelname,'arm':arm,'mode':mode,'p1':float(p[1]) if k==2 else None}
        for j,q in enumerate(p):row[f'p{j}']=float(q)
        records.append(row)
    pd.DataFrame(records).to_csv(dst/'test_predictions.csv',index=False)
    status={k:v for k,v in job.items() if not k.endswith('_ids')}
    status.update({'config_sha256':signature,'n_train':len(train_ids),'n_test':len(test_ids),'n_channels':nc,'fs':fs,'n_classes':k,'train_only_normalisation':True,'test_not_used_for_selection':True,'n_inner_candidates':n_search,'inner_cv_bacc':search_mean,'refit_epochs':refit_epochs,'selected_hyperparameters':h,'outer_test_bacc':bacc(np.array([meta[s]['label'] for s in test_ids]),probs)})
    mark.write_text(json.dumps(status,indent=2));print('COMPLETE',dst,'BAcc',status['outer_test_bacc'],flush=True)
if __name__=='__main__':main()
