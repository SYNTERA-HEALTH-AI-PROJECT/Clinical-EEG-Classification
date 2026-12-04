from __future__ import annotations
import json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, log_loss

TASKS=["ASEEG_EC","ASEEG_EO","ADFTD_BINARY","ADFTD_THREECLASS"]

def load_config(path):
    p=Path(path).expanduser().resolve()
    cfg=json.loads(p.read_text(encoding="utf-8"))
    cfg["_config_dir"]=str(p.parent)
    return cfg

def package_relative(cfg,value):
    if not value:return None
    p=Path(value).expanduser()
    if p.is_absolute():return p.resolve()
    return (Path(cfg["_config_dir"])/p).resolve()

def r03_root(cfg):
    p=Path(cfg["r03_results_root"]).expanduser().resolve()
    if not p.is_dir():raise FileNotFoundError(f"R03 results root not found: {p}")
    missing=[t for t in TASKS if not (p/t).is_dir()]
    if missing:raise FileNotFoundError(f"Missing R03 task folders: {missing} under {p}")
    return p

def find_r02_root(cfg):
    explicit=cfg.get("r02_results_root","")
    if explicit:
        p=Path(explicit).expanduser().resolve()
        if p.is_dir():return p
    parent=r03_root(cfg).parent
    candidates=[parent/"R02_REPEATED_SPLITS",parent/"R02_REPEATED_SPLITS_V2",parent/"R02_REPEATED_CV"]
    for p in candidates:
        if p.is_dir():return p
    matches=[p for p in parent.iterdir() if p.is_dir() and p.name.upper().startswith("R02")]
    for p in matches:
        if all((p/f"{t}_outer_10x5.csv").is_file() for t in TASKS):return p
    # one-level recursive fallback
    for p in parent.glob("*/R02*"):
        if p.is_dir() and all((p/f"{t}_outer_10x5.csv").is_file() for t in TASKS):return p
    raise FileNotFoundError(f"Could not locate R02 repeated-split directory under {parent}")

def _read_r02(cfg,task,suffix):
    p=find_r02_root(cfg)/f"{task}_{suffix}.csv"
    if not p.is_file():raise FileNotFoundError(p)
    return pd.read_csv(p)

def load_outer(cfg,task):return _read_r02(cfg,task,"outer_10x5")
def load_inner(cfg,task):return _read_r02(cfg,task,"inner_4fold")
def load_participants(cfg,task):return _read_r02(cfg,task,"participants_used")

def label_map(task):
    if task.startswith("ASEEG_"):return {"HC":0,"SZ":1}
    if task=="ADFTD_BINARY":return {"HC":0,"AD":1}
    if task=="ADFTD_THREECLASS":return {"HC":0,"FTD":1,"AD":2}
    raise KeyError(task)

def add_numeric_label(df,task):
    out=df.copy();lm=label_map(task)
    if "diagnosis" not in out.columns:raise ValueError("diagnosis column missing")
    out["y"]=out["diagnosis"].map(lm)
    if out["y"].isna().any():raise ValueError(f"Unknown diagnoses: {out.loc[out.y.isna(),'diagnosis'].unique().tolist()}")
    out["y"]=out["y"].astype(int);return out

def canonical_pid_col(df):
    for c in ["participant_id","subject_id","original_rec"]:
        if c in df.columns:return c
    raise ValueError(f"No participant ID column in {df.columns.tolist()}")

def resolve_data_root(cfg,task):
    spec=cfg["data"][task]
    if spec["kind"]=="aseeg_npz":
        p=Path(spec["root"]).expanduser().resolve()
        if not p.is_dir():raise FileNotFoundError(p)
        return p
    if spec["kind"]=="adftd_archive":
        cache=Path(cfg["adftd_archives"]["cache_root"]).expanduser().resolve()
        m=cache/"R04_ADFTD_PREPARED_MANIFEST.json"
        if not m.is_file():raise FileNotFoundError(f"ADFTD cache not prepared: {m}")
        j=json.loads(m.read_text(encoding="utf-8"))
        if j.get("status")!="READY":raise RuntimeError(f"ADFTD cache not READY: {j}")
        p=Path(j["prepared_root"]).expanduser().resolve()
        if not (p/spec["annotation"]).is_file():raise FileNotFoundError(p/spec["annotation"])
        if not (p/"data").is_dir():raise FileNotFoundError(p/"data")
        return p
    raise ValueError(spec["kind"])

def merge_optional_retention(meta,cfg,csv_path):
    if not csv_path:
        meta["retention"]=np.nan;return meta
    p=package_relative(cfg,csv_path)
    if not p.is_file():raise FileNotFoundError(p)
    q=pd.read_csv(p);pid=canonical_pid_col(q);rc=None
    for c in ["retention_rate","retention","retention_fraction"]:
        if c in q.columns:rc=c;break
    if rc is None:raise ValueError(f"Retention column not found in {p}")
    q=q[[pid,rc]].rename(columns={pid:"participant_id",rc:"retention"})
    return meta.merge(q,on="participant_id",how="left")

def load_task_metadata(cfg,task):
    meta=load_participants(cfg,task).copy()
    if "participant_id" not in meta.columns:meta=meta.rename(columns={canonical_pid_col(meta):"participant_id"})
    meta["participant_id"]=meta["participant_id"].astype(str)
    meta=add_numeric_label(meta,task)
    spec=cfg["data"][task];root=resolve_data_root(cfg,task)
    if spec["kind"]=="aseeg_npz":
        sm=root/"subject_manifest.csv"
        if sm.exists():
            s=pd.read_csv(sm);pid=canonical_pid_col(s);s=s.rename(columns={pid:"participant_id"});s["participant_id"]=s["participant_id"].astype(str)
            for c in ["age","duration_sec","n_segments"]:
                if c in s.columns and c not in meta.columns:meta=meta.merge(s[["participant_id",c]],on="participant_id",how="left")
        if "duration_sec" not in meta.columns and "n_segments" in meta.columns:meta["duration_sec"]=(meta["n_segments"]-1)*0.5+1.0
        meta=merge_optional_retention(meta,cfg,spec.get("qc_retention_csv",""))
    else:
        ann=pd.read_csv(root/spec["annotation"]);pid=canonical_pid_col(ann);ann[pid]=ann[pid].astype(str)
        counts=ann.groupby(pid).size().rename("n_segments").reset_index().rename(columns={pid:"participant_id"});counts["duration_sec"]=counts["n_segments"].astype(float)
        meta=meta.merge(counts,on="participant_id",how="left")
        if "retention" not in meta.columns:meta["retention"]=np.nan
    for c in ["age","sex","duration_sec","retention","mmse"]:
        if c not in meta.columns:meta[c]=np.nan
    return meta

def ece_score(y,P,n_bins=10):
    y=np.asarray(y);P=np.asarray(P,float)
    if P.ndim==1:conf=np.maximum(P,1-P);pred=(P>=.5).astype(int)
    else:conf=P.max(1);pred=P.argmax(1)
    cor=(pred==y).astype(float);edges=np.linspace(0,1,n_bins+1);ece=0.
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(conf>=lo)&((conf<hi) if hi<1 else (conf<=hi))
        if m.any():ece+=m.mean()*abs(cor[m].mean()-conf[m].mean())
    return float(ece)

def multiclass_brier(y,P):
    y=np.asarray(y,int);P=np.asarray(P,float);Y=np.eye(P.shape[1])[y];return float(np.mean(np.sum((P-Y)**2,axis=1)))

def compute_metrics(y,P):
    y=np.asarray(y,int);P=np.asarray(P,float)
    if P.ndim==1:
        pred=(P>=.5).astype(int);auc=roc_auc_score(y,P) if len(np.unique(y))==2 else np.nan;brier=float(np.mean((P-y)**2));ll=float(log_loss(y,np.c_[1-P,P],labels=[0,1]))
    else:
        pred=P.argmax(1)
        try:auc=float(roc_auc_score(y,P,multi_class="ovr",average="macro"))
        except Exception:auc=np.nan
        brier=multiclass_brier(y,P);ll=float(log_loss(y,P,labels=list(range(P.shape[1]))))
    return {"n":int(len(y)),"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),"auroc":float(auc) if np.isfinite(auc) else np.nan,"brier":float(brier),"ece":ece_score(y,P),"log_loss":ll}

def outer_train_test_ids(outer,repeat,fold):
    q=outer[(outer.repeat==repeat)&(outer.outer_fold==fold)];tr=q.loc[q["split"]=="outer_train","participant_id"].astype(str).tolist();te=q.loc[q["split"]=="outer_test","participant_id"].astype(str).tolist()
    if set(tr)&set(te):raise RuntimeError("Outer train/test overlap")
    return tr,te

def inner_cv_pairs(inner,repeat,outer_fold,ids):
    q=inner[(inner.repeat==repeat)&(inner.outer_fold==outer_fold)];idx={s:i for i,s in enumerate(np.asarray(ids))};pairs=[]
    for k in sorted(q.inner_fold.unique()):
        z=q[q.inner_fold==k];tr=[idx[s] for s in z.loc[z["split"]=="inner_train","participant_id"].astype(str) if s in idx];va=[idx[s] for s in z.loc[z["split"]=="inner_val","participant_id"].astype(str) if s in idx]
        if not tr or not va:raise RuntimeError(f"Empty inner fold {repeat}/{outer_fold}/{k}")
        pairs.append((np.asarray(tr),np.asarray(va)))
    if len(pairs)!=4:raise RuntimeError("Expected 4 inner folds")
    return pairs

def load_r03_pd_predictions(cfg,task):
    td=r03_root(cfg)/task;files=sorted([p for p in td.rglob("test_subject_predictions.csv") if "participant_disjoint" in str(p)])
    if not files:raise RuntimeError(f"No participant-disjoint predictions under {td}")
    frames=[pd.read_csv(p) for p in files];d=pd.concat(frames,ignore_index=True)
    if task.startswith("ASEEG_") and "label" in d.columns and "y" not in d.columns:d=d.rename(columns={"label":"y"})
    elif not task.startswith("ASEEG_") and "y_true" in d.columns and "y" not in d.columns:d=d.rename(columns={"y_true":"y"})
    return d

def save_figure(fig,outdir,stem):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(out/f"{stem}.png",dpi=300,bbox_inches="tight");fig.savefig(out/f"{stem}.pdf",bbox_inches="tight")
