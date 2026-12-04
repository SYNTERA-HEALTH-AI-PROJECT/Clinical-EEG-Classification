"""Shared, fail-closed R07 ASEEG XAI reliability utilities.
Main evaluation reuses R06 trained models and train-only normalizers.
No test participant is used for model/parameter selection.
"""
from __future__ import annotations
import os, sys, json, time, math, hashlib, random, tempfile, itertools
from pathlib import Path
import numpy as np
import pandas as pd

TASKS = ('ASEEG_EC','ASEEG_EO')
BANDS = {'delta':(1.,4.),'theta':(4.,8.),'alpha':(8.,13.),'beta':(13.,30.),'gamma':(30.,45.)}
CHANNELS=19

def load_cfg(path):
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    return d

def hashseed(*args):
    return int(hashlib.sha256('|'.join(map(str,args)).encode()).hexdigest()[:8],16)

def sha256file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    t.replace(p)

def log(p,message):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    msg=f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}'
    print(msg,flush=True)
    with p.open('a',encoding='utf-8') as f:f.write(msg+'\n')

def update_progress(p,**data):
    p=Path(p); d={}
    if p.is_file():
        try:d=json.loads(p.read_text())
        except:pass
    d.update(data);d['last_update_utc']=pd.Timestamp.utcnow().isoformat();write_json(p,d)

def resolve_r06(cfg):
    choices=[cfg['r06_root']]+cfg.get('r06_root_fallbacks',[])
    for x in choices:
        root=Path(x)
        if (root/'06_FINAL'/'R06_STATUS.json').is_file() and (root/'01_FACTORIAL').is_dir():return root
    raise FileNotFoundError('R06 results not found. Set r06_root in R07_CONFIG.json to the extracted R06_QC_FACTORIAL directory. Tried: '+repr(choices))

def read_job(cfg,stage,jobid):
    root=Path(__file__).resolve().parents[1]
    m={'main':'main','shap':'shap','validation_ranking':'validation_ranking','retraining':'retraining','label_random':'label_random'}
    if stage not in m:raise ValueError(stage)
    p=root/'jobs'/f'R07_{m[stage]}_ASSIGNMENTS.csv'; df=pd.read_csv(p)
    q=df.loc[df.job_id==int(jobid)]
    if len(q)!=1:raise ValueError(f'Unknown {stage} job {jobid} in {p}')
    row=q.iloc[0].to_dict()
    row['repeat']=int(row['repeat']);row['fold']=int(row['fold']);row['seed']=int(row['seed'])
    return row

def get_run(cfg,row):
    root=resolve_r06(cfg)
    p=root/'01_FACTORIAL'/row['condition']/f"rep{row['repeat']:02d}_fold{row['fold']}_seed{row['seed']}_trainALL"
    if not p.is_dir():raise FileNotFoundError(f'R06 checkpoint run is missing: {p}')
    for name in ['best.pt','train_norm.npz','test_ALL_subject_predictions.csv','val_ALL_subject_predictions.csv','metrics.json']:
        if not (p/name).is_file():raise FileNotFoundError(p/name)
    return p

def subject_info(cfg,condition):
    root=Path(cfg['conditions'][condition]);p=root/'subject_manifest.csv'
    if not p.is_file():raise FileNotFoundError(p)
    df=pd.read_csv(p,dtype={'subject_id':str})
    if not {'subject_id','label'}.issubset(df):raise ValueError(f'Expected subject_id,label in {p}')
    if df.subject_id.duplicated().any():raise ValueError('Duplicate subject in '+str(p))
    expected=101 if condition=='ASEEG_EC' else 97
    if len(df)!=expected:raise RuntimeError(f'{condition}: expected {expected} participants, found {len(df)}')
    return df

def partition(cfg,row):
    run=get_run(cfg,row)
    allids=set(subject_info(cfg,row['condition']).subject_id.astype(str))
    test=pd.read_csv(run/'test_ALL_subject_predictions.csv')
    val=pd.read_csv(run/'val_ALL_subject_predictions.csv')
    for d in (test,val):
        if 'subject_id' not in d:raise ValueError('R06 participant predictions must include subject_id')
    te=set(test.subject_id.astype(str));va=set(val.subject_id.astype(str))
    if te & va:raise RuntimeError('Participant leakage: test/val overlap')
    if not te.issubset(allids) or not va.issubset(allids):raise RuntimeError('IDs mismatch R06/raw')
    tr=allids-te-va
    # EO common-cohort factorial excludes sz17 from ALL roles.
    if row['condition']=='ASEEG_EO':tr.discard('sz17')
    R=json.loads((run/'metrics.json').read_text())
    for name,ids in [('train',tr),('val',va),('test',te)]:
        expected=R.get(f'{name}_participants')
        if expected is not None and len(ids)!=int(expected):raise RuntimeError(f'{name} ids mismatch R06: {len(ids)} != {expected}')
    return sorted(tr),sorted(va),sorted(te)

def load_bag(cfg,condition,sid):
    p=Path(cfg['conditions'][condition])/'subjects'/f'{sid}.npz'
    if not p.is_file():raise FileNotFoundError(p)
    with np.load(p,allow_pickle=False) as f:
        X=np.asarray(f['X'],dtype=np.float32)
    if X.ndim!=3 or X.shape[1:]!=(19,128) or not np.isfinite(X).all():
        raise ValueError(f'Invalid raw windows: {p} {X.shape}')
    if X.shape[0]==0:raise ValueError(f'Empty bag: {sid}')
    return X

def model_and_norm(cfg,row,device=None):
    import torch
    repo=Path(cfg['repo']); model_file=repo/'src'/'model.py'
    if not model_file.is_file():raise FileNotFoundError(f'Official MTDNet source missing: {model_file}. Run setup script first.')
    model_sha=sha256file(model_file)
    sys.path.insert(0,str(model_file.parent))
    from model import RNN_EEG
    if device is None:device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run=get_run(cfg,row)
    c=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if c.get('model_sha256') and c['model_sha256']!=model_sha:
        raise RuntimeError('MODEL SOURCE MISMATCH: R06 model_sha256 != local official src/model.py sha256. Do not change model source or continue.')
    model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
    model.load_state_dict(c['state'],strict=True);model.eval()
    with np.load(run/'train_norm.npz',allow_pickle=False) as f:
        mu=np.asarray(f['mean'],np.float32);sd=np.asarray(f['std'],np.float32)
    if mu.shape!=(19,) or sd.shape!=(19,) or (sd<=0).any():raise ValueError('Invalid R06 train-only normalization')
    return model,mu,sd,device,run,int(c.get('epoch',-1))

def norm_raw(X,mu,sd):
    x=np.asarray(X,dtype=np.float32)
    return np.clip((x-mu[None,:,None])/sd[None,:,None],-12,12).astype(np.float32)

def score_prob(model, x, device, batch=96, target=1):
    import torch
    x=np.asarray(x,np.float32)
    if not len(x):return np.empty(0,np.float32)
    out=[]
    model.eval()
    with torch.no_grad():
        for i in range(0,len(x),batch):
            t=torch.as_tensor(np.ascontiguousarray(x[i:i+batch]),device=device)
            out.append(model(t).softmax(1)[:,target].detach().cpu().numpy())
    return np.concatenate(out)

def fixed_windows(cfg,condition,sid,draw,n=6):
    X=load_bag(cfg,condition,sid)
    rng=np.random.default_rng(hashseed('r07_windows',condition,sid,draw))
    ix=np.sort(rng.choice(len(X),size=min(len(X),n),replace=False))
    return X[ix],ix

def donor_windows(cfg,condition,sid,train_ids,n,draw):
    choices=[x for x in train_ids if x!=sid]
    if not choices:raise RuntimeError('No participant-disjoint donor in training set')
    did=choices[hashseed('donor',condition,sid)%len(choices)]
    d=load_bag(cfg,condition,did)
    r=np.random.default_rng(hashseed('donor_windows',condition,sid,draw))
    idx=r.choice(len(d),size=n,replace=len(d)<n)
    return d[idx],did

def spearman_scores(a,b):
    from scipy.stats import spearmanr
    x=np.asarray(a,float);y=np.asarray(b,float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():return np.nan
    if np.max(x)-np.min(x)<1e-12 or np.max(y)-np.min(y)<1e-12:return np.nan
    return float(spearmanr(x,y).statistic)

def rank_order(scores):
    x=np.asarray(scores,float)
    if x.shape!=(19,) or not np.isfinite(x).all():raise ValueError('Channel score shape/finite error')
    return np.argsort(-x,kind='stable').astype(int)

def overlap(a,b,k=3):
    return int(len(set(rank_order(a)[:k])&set(rank_order(b)[:k])))

def kendall_w(score_arrays):
    from scipy.stats import rankdata
    arr=np.asarray(score_arrays,float)
    if arr.ndim!=2 or arr.shape[1]!=19 or len(arr)<2:return np.nan
    R=np.asarray([rankdata(-r,method='average') for r in arr])
    m,n=R.shape;total=R.sum(axis=0)
    S=float(np.square(total-total.mean()).sum())
    ties=0.
    for r in R:
        _,counts=np.unique(r,return_counts=True)
        ties+=float(np.sum(counts**3-counts))
    den=m*m*(n**3-n)-m*ties
    return (12*S/den) if den>0 else np.nan

def score_mean_replacement(model,X,mu,sd,device,batch=96):
    original=score_prob(model,norm_raw(X,mu,sd),device,batch)
    ranks=[];mags=[]
    for ch in range(19):
        xp=X.copy();xp[:,ch,:]=xp[:,ch,:].mean(axis=-1,keepdims=True)
        orig=norm_raw(X,mu,sd);pert=norm_raw(xp,mu,sd)
        ranks.append(float(np.abs(score_prob(model,pert,device,batch)-original).mean()))
        mags.append(float(np.abs(pert-orig).mean()))
    return np.array(ranks),np.array(mags)

def score_shift(model,X,mu,sd,device,batch=96):
    xn=norm_raw(X,mu,sd);orig=score_prob(model,xn,device,batch)
    ranks=[];mags=[]
    for ch in range(19):
        xp=xn.copy();xp[:,ch,:]=np.roll(xp[:,ch,:],32,axis=-1)
        ranks.append(float(np.abs(score_prob(model,xp,device,batch)-orig).mean()))
        mags.append(float(np.abs(xp-xn).mean()))
    return np.array(ranks),np.array(mags)

def score_swap(model,X,donor,mu,sd,device,batch=96):
    xn=norm_raw(X,mu,sd);dn=norm_raw(donor,mu,sd);orig=score_prob(model,xn,device,batch)
    ranks=[];mags=[]
    for ch in range(19):
        xp=xn.copy();xp[:,ch,:]=dn[:,ch,:]
        ranks.append(float(np.abs(score_prob(model,xp,device,batch)-orig).mean()))
        mags.append(float(np.abs(xp-xn).mean()))
    return np.array(ranks),np.array(mags)

def score_integrated_gradients(model,X,mu,sd,device,steps=16,target=1):
    import torch
    xn=norm_raw(X,mu,sd)
    inp=torch.as_tensor(xn,dtype=torch.float32,device=device)
    base=torch.zeros_like(inp);acc=torch.zeros_like(inp)
    model.eval()
    for step in range(1,steps+1):
        q=(base+(step/steps)*(inp-base)).detach().requires_grad_(True)
        y=model(q).softmax(1)[:,target].sum()
        grad=torch.autograd.grad(y,q,retain_graph=False,create_graph=False)[0]
        acc+=grad.detach()
    attr=((inp-base)*(acc/steps)).detach().abs().mean((0,2)).cpu().numpy()
    return np.asarray(attr,float)

def score_frequency_occlusion(model,X,mu,sd,device,batch=96):
    xn=norm_raw(X,mu,sd);orig=score_prob(model,xn,device,batch)
    fft=np.fft.rfft(X,axis=-1);freq=np.fft.rfftfreq(X.shape[-1],1/128.)
    out=[]
    for band,(lo,hi) in BANDS.items():
        mask=(freq>=lo)&(freq<hi)
        for ch in range(19):
            fp=fft.copy();fp[:,ch,mask]=0
            xp=np.fft.irfft(fp,n=X.shape[-1],axis=-1).astype(np.float32)
            pp=score_prob(model,norm_raw(xp,mu,sd),device,batch)
            out.append({'band':band,'channel':ch,'importance':float(np.abs(pp-orig).mean())})
    return out

def faith_curves(model,X,mu,sd,device,ranking,target=None,random_controls=5):
    xn=norm_raw(X,mu,sd)
    p=score_prob(model,xn,device,target=1)
    if target is None:target=int(np.mean(p)>=0.5)
    zeros=np.zeros_like(xn)
    def curves(order):
        de=[];ins=[]
        for k in range(20):
            xd=xn.copy();xi=zeros.copy()
            if k:
                xd[:,order[:k],:]=0
                xi[:,order[:k],:]=xn[:,order[:k],:]
            de.append(float(score_prob(model,xd,device,target=target).mean()))
            ins.append(float(score_prob(model,xi,device,target=target).mean()))
        return de,ins
    dr,ir=curves(np.asarray(ranking,int))
    return {'target_class':target,'deletion_auc':float(np.trapezoid(dr,dx=1/19)),
            'insertion_auc':float(np.trapezoid(ir,dx=1/19)),
            'deletion_curve':dr,'insertion_curve':ir}


def matched_dose_control(model,X,donor,mu,sd,device,batch=96):
    """Interpolate each perturbation toward the original signal to equalize
    mean absolute normalized input change (L1) per channel across methods.
    Uses only test inputs for attribution characterization, never model selection.
    """
    xn=norm_raw(X,mu,sd);dn=norm_raw(donor,mu,sd)
    base=score_prob(model,xn,device,batch)
    kinds={'mean_replacement':[], 'circular_shift':[], 'cross_participant_swap':[]}
    dose=[]
    for ch in range(19):
        pert={}
        a=xn.copy();a[:,ch,:]=np.clip((X[:,ch,:].mean(-1,keepdims=True)-mu[ch])/sd[ch],-12,12);pert['mean_replacement']=a
        b=xn.copy();b[:,ch,:]=np.roll(b[:,ch,:],32,axis=-1);pert['circular_shift']=b
        c=xn.copy();c[:,ch,:]=dn[:,ch,:];pert['cross_participant_swap']=c
        magnitudes={k:float(np.abs(v-xn).mean()) for k,v in pert.items()}
        target=min(magnitudes.values());dose.append(target)
        for name,xp in pert.items():
            scale=target/max(magnitudes[name],1e-12)
            matched=xn+scale*(xp-xn)
            kinds[name].append(float(np.abs(score_prob(model,matched,device,batch)-base).mean()))
    return {k:v for k,v in kinds.items()},dose
