from __future__ import annotations
import gc,hashlib,json,random,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score,confusion_matrix,log_loss
from sklearn.model_selection import StratifiedKFold

TASKS=["ADFTD_BINARY","ADFTD_THREECLASS"]

def load_config(path): return json.loads(Path(path).read_text())
def now_iso(): return datetime.now(timezone.utc).isoformat()
def atomic_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
def logmsg(path,msg):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);line=f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}";print(line,flush=True)
    with p.open("a") as f:f.write(line+"\n");f.flush()
def heartbeat(path,**kw):
    p=Path(path);st={}
    if p.is_file():
        try:st=json.loads(p.read_text())
        except:st={}
    st.update(kw);st["last_update_utc"]=now_iso();atomic_json(p,st)

def r02_root(cfg):
    p=Path(cfg["revision_results_root"])/"R02_REPEATED_SPLITS"
    if not p.is_dir():raise FileNotFoundError(p)
    return p
def load_outer(cfg,task):return pd.read_csv(r02_root(cfg)/f"{task}_outer_10x5.csv")
def load_inner(cfg,task):return pd.read_csv(r02_root(cfg)/f"{task}_inner_4fold.csv")
def load_participants(cfg,task):return pd.read_csv(r02_root(cfg)/f"{task}_participants_used.csv")

def _validate_prepared_root(root):
    root=Path(root)
    data=root/"data"
    b=root/"annot_all_hc-ad.csv"
    t=root/"annot_all_hc-ftd-ad.csv"

    if not root.is_dir() or not data.is_dir() or not b.is_file() or not t.is_file():
        return None

    bd=pd.read_csv(b)
    td=pd.read_csv(t)

    if bd.original_rec.nunique()!=65 or len(bd)!=53215:
        return None
    if td.original_rec.nunique()!=88 or len(td)!=69794:
        return None

    for df in (bd,td):
        for fn in df.crop_file.astype(str).unique():
            if not (data/fn).is_file():
                return None

    return root


def prepared_root(cfg):
    ac=cfg["adftd_archives"]

    # Preferred: reuse validated R04 cache.
    r04_cache=Path(ac.get(
        "reuse_r04_cache_root",
        "/content/drive/MyDrive/ASEEG/Revision/"
        "CLINICAL_EEG_REVISION_RESULTS/R04_ADFTD_PREPARED_CACHE"
    ))

    r04_manifest=r04_cache/"R04_ADFTD_PREPARED_MANIFEST.json"

    if r04_manifest.is_file():
        try:
            j=json.loads(r04_manifest.read_text())
            p=_validate_prepared_root(j["prepared_root"])
            if p is not None:
                return p
        except Exception:
            pass

    # Support a copied R04 cache even if the manifest is missing.
    candidates=[r04_cache]
    if r04_cache.is_dir():
        candidates.extend([p for p in r04_cache.iterdir() if p.is_dir()])

    for c in candidates:
        p=_validate_prepared_root(c)
        if p is not None:
            return p

    # Fallback to an R05-specific prepared cache.
    r05_cache=Path(ac["cache_root"])
    r05_manifest=r05_cache/"R05_ADFTD_PREPARED_MANIFEST.json"

    if r05_manifest.is_file():
        j=json.loads(r05_manifest.read_text())
        p=_validate_prepared_root(j["prepared_root"])
        if p is not None:
            return p

    raise FileNotFoundError(
        "No validated ADFTD prepared cache found. "
        f"Preferred R04 cache: {r04_cache}. "
        "If unavailable, run 00_prepare_adftd_from_archives.py once "
        "to build the R05 fallback cache."
    )

def load_annotation(cfg,task):
    fn="annot_all_hc-ad.csv" if task=="ADFTD_BINARY" else "annot_all_hc-ftd-ad.csv"
    d=pd.read_csv(prepared_root(cfg)/fn);exp=65 if task=="ADFTD_BINARY" else 88
    if d.original_rec.nunique()!=exp:raise RuntimeError((task,d.original_rec.nunique(),exp))
    return d

def split_ids(cfg,task,repeat,fold,inner_fold=1):
    o=load_outer(cfg,task);i=load_inner(cfg,task)
    oq=o[(o.repeat==repeat)&(o.outer_fold==fold)]
    te=oq.loc[oq.split=="outer_test","participant_id"].astype(str).tolist()
    iq=i[(i.repeat==repeat)&(i.outer_fold==fold)&(i.inner_fold==inner_fold)]
    tr=iq.loc[iq.split=="inner_train","participant_id"].astype(str).tolist()
    va=iq.loc[iq.split=="inner_val","participant_id"].astype(str).tolist()
    if set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te):raise RuntimeError("participant leakage")
    return tr,va,te

def loso_ids(cfg,task,test_subject,split_seed=2026):
    m=load_participants(cfg,task).copy()
    if test_subject not in set(m.participant_id.astype(str)):raise ValueError(test_subject)
    r=m[m.participant_id.astype(str)!=str(test_subject)].reset_index(drop=True)
    strata=r.diagnosis.astype(str)+"__"+r.sex.astype(str)
    if strata.value_counts().min()<5:strata=r.diagnosis.astype(str)
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=split_seed)
    it,iv=next(skf.split(np.zeros(len(r)),strata))
    tr=r.iloc[it].participant_id.astype(str).tolist();va=r.iloc[iv].participant_id.astype(str).tolist();te=[str(test_subject)]
    return tr,va,te

def make_dfs(ann,trids,vaids,teids):
    tr=ann[ann.original_rec.astype(str).isin(trids)].reset_index(drop=True)
    va=ann[ann.original_rec.astype(str).isin(vaids)].reset_index(drop=True)
    te=ann[ann.original_rec.astype(str).isin(teids)].reset_index(drop=True)
    if set(tr.original_rec)&set(va.original_rec) or set(tr.original_rec)&set(te.original_rec) or set(va.original_rec)&set(te.original_rec):raise RuntimeError("leakage")
    return tr,va,te

def seed_all(seed,torch):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def cleanup(torch=None):
    gc.collect()
    if torch is not None and torch.cuda.is_available():torch.cuda.empty_cache()

def binary_metrics(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float);yh=(p>=.5).astype(int)
    out={"n":len(y),"accuracy":accuracy_score(y,yh),"balanced_accuracy":balanced_accuracy_score(y,yh),"macro_f1":f1_score(y,yh,average="macro",zero_division=0),"confusion":confusion_matrix(y,yh,labels=[0,1]).tolist(),"brier":float(np.mean((p-y)**2)),"log_loss":log_loss(y,np.c_[1-p,p],labels=[0,1])}
    out["auroc"]=roc_auc_score(y,p) if len(np.unique(y))==2 else None
    return {k:(float(v) if isinstance(v,(np.floating,float)) else v) for k,v in out.items()}
def multiclass_metrics(y,P):
    y=np.asarray(y,int);P=np.asarray(P,float);yh=P.argmax(1);Y=np.eye(P.shape[1])[y]
    out={"n":len(y),"accuracy":accuracy_score(y,yh),"balanced_accuracy":balanced_accuracy_score(y,yh),"macro_f1":f1_score(y,yh,average="macro",zero_division=0),"confusion":confusion_matrix(y,yh,labels=list(range(P.shape[1]))).tolist(),"brier":float(np.mean(np.sum((P-Y)**2,axis=1))),"log_loss":log_loss(y,P,labels=list(range(P.shape[1])))}
    try:out["auroc"]=roc_auc_score(y,P,multi_class="ovr",average="macro")
    except:out["auroc"]=None
    return {k:(float(v) if isinstance(v,(np.floating,float)) else v) for k,v in out.items()}
def ad_ftd_pairwise_auc(y,P):
    y=np.asarray(y,int);P=np.asarray(P,float);m=np.isin(y,[1,2]);yy=(y[m]==2).astype(int);den=P[m,1]+P[m,2];s=np.divide(P[m,2],den,out=np.full_like(den,.5),where=den>0)
    return float(roc_auc_score(yy,s)) if len(np.unique(yy))==2 else None
def model_hash(cfg):
    p=Path(cfg["official_repo"])/"src"/"model.py";return hashlib.sha256(p.read_bytes()).hexdigest()
def window_weights(train_df,classes):
    c=train_df.label.value_counts().to_dict();n=sum(c.get(k,0) for k in classes);K=len(classes)
    return [n/(K*c[k]) for k in classes]

def train_model(cfg,task,tr,va,te,run_dir,seed,out_classes,target_map=None,class_weights=None,allow_unmapped_test=False):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset,DataLoader

    repo=Path(cfg["official_repo"]);sys.path.insert(0,str(repo/"src"));from model import RNN_EEG
    run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True)
    progress=run_dir/"PROGRESS.json";log=run_dir/"progress.log"

    seed_all(seed,torch)
    prep=prepared_root(cfg)
    epochs=int(cfg["epochs"])
    batch=int(cfg["batch_size"])
    nw=int(cfg["num_workers"])
    log_every=max(1,int(cfg.get("log_every_batches",20)))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_t0=time.time()

    if target_map is None:target_map={i:i for i in range(out_classes)}

    logmsg(log,"="*72)
    logmsg(log,f"RUN START | task={task} | seed={seed} | device={device}")
    logmsg(log,f"participants | train={tr.original_rec.nunique()} | val={va.original_rec.nunique()} | test={te.original_rec.nunique()}")
    logmsg(log,f"windows | train={len(tr)} | val={len(va)} | test={len(te)}")
    logmsg(log,f"epochs={epochs} | batch_size={batch} | num_workers={nw} | log_every_batches={log_every}")
    logmsg(log,f"prepared_root={prep}")
    heartbeat(progress,status="RUNNING",stage="initializing",task=task,seed=seed,device=str(device),epochs=epochs,batch_size=batch,train_participants=int(tr.original_rec.nunique()),val_participants=int(va.original_rec.nunique()),test_participants=int(te.original_rec.nunique()),train_windows=int(len(tr)),val_windows=int(len(va)),test_windows=int(len(te)),elapsed_minutes=0.0)

    class DS(Dataset):
        def __init__(self,df,aug=False,allow=False):self.df=df.reset_index(drop=True);self.aug=aug;self.allow=allow
        def __len__(self):return len(self.df)
        def __getitem__(self,i):
            r=self.df.iloc[i];x=np.load(prep/"data"/str(r.crop_file),allow_pickle=False).astype(np.float32,copy=True)
            x=x-x.mean(1,keepdims=True);sd=float(x.std());x=x/(sd if sd>=1e-8 else 1.)
            if self.aug:
                if random.random()>.5:x=np.flip(x,1).copy()
                if random.random()>.5:np.random.shuffle(x)
                if random.random()>.5:
                    ix=np.random.choice(np.arange(500),replace=False,size=100);x[:,ix]=0
            orig=int(r.label)
            if orig in target_map:y=int(target_map[orig])
            elif self.allow:y=-1
            else:raise RuntimeError(f"unmapped {orig}")
            return torch.from_numpy(np.ascontiguousarray(x)),y,str(r.original_rec),orig

    def loader(df,aug=False,shuffle=False,allow=False):
        kw=dict(batch_size=batch,shuffle=shuffle,num_workers=nw,pin_memory=torch.cuda.is_available(),drop_last=shuffle)
        if nw>0:kw.update(persistent_workers=True,prefetch_factor=2)
        return DataLoader(DS(df,aug,allow),**kw)

    trdl=loader(tr,True,True);vadl=loader(va);tedl=loader(te,allow=allow_unmapped_test)
    model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=out_classes).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=float(cfg["learning_rate"]),weight_decay=float(cfg["weight_decay"]))
    sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=float(cfg["scheduler_gamma"]))
    wt=None if class_weights is None else torch.tensor(class_weights,dtype=torch.float32,device=device)

    def pred(dl,stage_name="prediction",epoch=None):
        model.eval();rows=[];n_batches=len(dl);t0=time.time()
        logmsg(log,f"{stage_name.upper()} START" + (f" | epoch={epoch}/{epochs}" if epoch is not None else "") + f" | batches={n_batches}")
        heartbeat(progress,status="RUNNING",stage=stage_name,epoch=epoch,epochs=epochs,batch=0,batches=n_batches,elapsed_minutes=(time.time()-run_t0)/60)
        with torch.inference_mode():
            for bi,(x,y,s,o) in enumerate(dl,1):
                P=torch.softmax(model(x.to(device)),1).cpu().numpy()
                for si,yi,oi,pi in zip(s,y.numpy(),o.numpy(),P):rows.append((str(si),int(yi),int(oi),*map(float,pi)))
                if bi==1 or bi%log_every==0 or bi==n_batches:
                    logmsg(log,f"{stage_name} | batch {bi}/{n_batches} | stage_time={(time.time()-t0)/60:.1f}m | total={(time.time()-run_t0)/60:.1f}m")
                    heartbeat(progress,status="RUNNING",stage=stage_name,epoch=epoch,epochs=epochs,batch=bi,batches=n_batches,stage_minutes=(time.time()-t0)/60,elapsed_minutes=(time.time()-run_t0)/60)
        cols=["participant_id","y_model","y_original"]+[f"p{k}" for k in range(out_classes)]
        d=pd.DataFrame(rows,columns=cols);agg={"y_model":("y_model","first"),"y_original":("y_original","first"),"n_windows":("y_model","size")}
        for k in range(out_classes):agg[f"p{k}"]=(f"p{k}","mean")
        out=d.groupby("participant_id",sort=True).agg(**agg).reset_index()
        logmsg(log,f"{stage_name.upper()} COMPLETE | participants={len(out)} | time={(time.time()-t0)/60:.1f}m")
        return out

    state=run_dir/"resume_state.pt";bestp=run_dir/"best_subject_val.pt";hist=[];best=-1.;bestb=-1.;start=1
    if state.is_file():
        st=torch.load(state,map_location=device,weights_only=False);model.load_state_dict(st["model"]);opt.load_state_dict(st["opt"]);sched.load_state_dict(st["sched"]);hist=st["hist"];best=st["best"];bestb=st["bestb"];start=st["epoch"]+1;random.setstate(st["py"]);np.random.set_state(st["np"]);torch.set_rng_state(st["torch"].cpu())
        if torch.cuda.is_available() and st.get("cuda") is not None:torch.cuda.set_rng_state_all([s.to(torch.uint8).cpu() if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8).cpu() for s in st["cuda"]])
        logmsg(log,f"RESUME DETECTED | last_completed_epoch={start-1} | next_epoch={start}")
        heartbeat(progress,status="RUNNING",stage="resume",epoch=start-1,epochs=epochs,next_epoch=start,best_val_macro_f1=best,best_val_balanced_accuracy=bestb,elapsed_minutes=(time.time()-run_t0)/60)
    else:
        logmsg(log,"FRESH RUN | starting from epoch 1")

    for ep in range(start,epochs+1):
        ep_t0=time.time();model.train();ls=0.;seen=0;n_batches=len(trdl)
        logmsg(log,f"EPOCH {ep:02d}/{epochs} START | train_batches={n_batches} | bestF1={best:.4f} | bestBAcc={bestb:.4f}")
        heartbeat(progress,status="RUNNING",stage="training",epoch=ep,epochs=epochs,batch=0,batches=n_batches,best_val_macro_f1=best,best_val_balanced_accuracy=bestb,elapsed_minutes=(time.time()-run_t0)/60)

        for bi,(x,y,_,_) in enumerate(trdl,1):
            opt.zero_grad(set_to_none=True);z=model(x.to(device));loss=F.cross_entropy(z,y.to(device),weight=wt);loss.backward();opt.step();ls+=float(loss.item())*len(y);seen+=len(y)
            if bi==1 or bi%log_every==0 or bi==n_batches:
                avg_loss=ls/max(seen,1)
                logmsg(log,f"epoch {ep:02d}/{epochs} | train batch {bi}/{n_batches} | avg_loss={avg_loss:.4f} | epoch_time={(time.time()-ep_t0)/60:.1f}m | total={(time.time()-run_t0)/60:.1f}m")
                heartbeat(progress,status="RUNNING",stage="training",epoch=ep,epochs=epochs,batch=bi,batches=n_batches,average_train_loss=avg_loss,best_val_macro_f1=best,best_val_balanced_accuracy=bestb,epoch_minutes=(time.time()-ep_t0)/60,elapsed_minutes=(time.time()-run_t0)/60)

        sched.step()
        logmsg(log,f"EPOCH {ep:02d}/{epochs} TRAIN COMPLETE | avg_loss={ls/max(seen,1):.4f} | validation starting")
        heartbeat(progress,status="RUNNING",stage="validation",epoch=ep,epochs=epochs,average_train_loss=ls/max(seen,1),elapsed_minutes=(time.time()-run_t0)/60)
        V=pred(vadl,"validation",ep)
        vm=binary_metrics(V.y_model,V.p1) if out_classes==2 else multiclass_metrics(V.y_model,V[[f"p{k}" for k in range(out_classes)]].to_numpy())
        improved=vm["macro_f1"]>best+1e-12 or(abs(vm["macro_f1"]-best)<=1e-12 and vm["balanced_accuracy"]>bestb+1e-12)
        if improved:
            best=vm["macro_f1"];bestb=vm["balanced_accuracy"];torch.save({"model":model.state_dict(),"epoch":ep,"val":vm},bestp)
            logmsg(log,f"NEW BEST | epoch={ep} | valF1={best:.4f} | valBAcc={bestb:.4f}")

        hist.append({"epoch":ep,"train_loss":ls/max(seen,1),"val_macro_f1":vm["macro_f1"],"val_balanced_accuracy":vm["balanced_accuracy"],"lr":opt.param_groups[0]["lr"]});pd.DataFrame(hist).to_csv(run_dir/"training_history.csv",index=False)
        torch.save({"model":model.state_dict(),"opt":opt.state_dict(),"sched":sched.state_dict(),"hist":hist,"best":best,"bestb":bestb,"epoch":ep,"py":random.getstate(),"np":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},state)
        heartbeat(progress,status="RUNNING",stage="epoch_complete",epoch=ep,epochs=epochs,val_macro_f1=vm["macro_f1"],val_balanced_accuracy=vm["balanced_accuracy"],best_val_macro_f1=best,best_val_balanced_accuracy=bestb,epoch_minutes=(time.time()-ep_t0)/60,elapsed_minutes=(time.time()-run_t0)/60,lr=float(opt.param_groups[0]["lr"]))
        logmsg(log,f"EPOCH {ep:02d}/{epochs} COMPLETE | loss={ls/max(seen,1):.4f} | valF1={vm['macro_f1']:.4f} | valBAcc={vm['balanced_accuracy']:.4f} | bestF1={best:.4f} | bestBAcc={bestb:.4f} | epoch={(time.time()-ep_t0)/60:.1f}m | total={(time.time()-run_t0)/60:.1f}m")

    logmsg(log,"TRAINING COMPLETE | loading best validation checkpoint")
    heartbeat(progress,status="RUNNING",stage="loading_best_checkpoint",epoch=epochs,epochs=epochs,elapsed_minutes=(time.time()-run_t0)/60)
    st=torch.load(bestp,map_location=device,weights_only=False);model.load_state_dict(st["model"])
    logmsg(log,f"BEST CHECKPOINT | epoch={int(st['epoch'])} | test prediction starting")
    T=pred(tedl,"test_prediction",int(st["epoch"]));T.to_csv(run_dir/"test_subject_predictions.csv",index=False)

    res={"status":"COMPLETE","seed":seed,"best_epoch":int(st["epoch"]),"train_participants":int(tr.original_rec.nunique()),"val_participants":int(va.original_rec.nunique()),"test_participants":int(te.original_rec.nunique()),"class_weights":class_weights,"official_model_sha256":model_hash(cfg),"test_used_for_selection":False}
    if not (T.y_model<0).any():
        if out_classes==2:res["test_metrics"]=binary_metrics(T.y_model,T.p1)
        else:
            P=T[[f"p{k}" for k in range(out_classes)]].to_numpy();res["test_metrics"]=multiclass_metrics(T.y_model,P);res["ad_ftd_pairwise_auroc"]=ad_ftd_pairwise_auc(T.y_model,P)

    atomic_json(run_dir/"run_metrics.json",res)
    heartbeat(progress,status="COMPLETE",stage="complete",epoch=epochs,epochs=epochs,best_epoch=int(st["epoch"]),elapsed_minutes=(time.time()-run_t0)/60)
    state.unlink(missing_ok=True)
    logmsg(log,f"RUN COMPLETE | best_epoch={int(st['epoch'])} | total_time={(time.time()-run_t0)/60:.1f}m")
    logmsg(log,"="*72)
    cleanup(torch)
    return T,res

