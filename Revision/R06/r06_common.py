from __future__ import annotations
import gc, hashlib, json, math, random, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, brier_score_loss, log_loss, confusion_matrix
)

CONDITIONS = ["ASEEG_EC", "ASEEG_EO"]
POLICIES = ["ALL", "STRICT"]

def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, obj):
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(p)

def logmsg(path, msg):
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    line=f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(line+"\n"); f.flush()

def heartbeat(path, **kwargs):
    p=Path(path); state={}
    if p.is_file():
        try: state=json.loads(p.read_text())
        except Exception: state={}
    state.update(kwargs); state["last_update_utc"]=now_iso()
    atomic_json(p, state)

def resolve_existing(candidates, kind="path", required=True):
    if isinstance(candidates, str):
        candidates=[candidates]
    for x in candidates:
        p=Path(x)
        if p.exists():
            return p
    if required:
        raise FileNotFoundError(f"No {kind} exists among candidates: {candidates}")
    return None

def revision_root(cfg):
    return resolve_existing(cfg["revision_results_root_candidates"], "revision results root")

def r02_root(cfg):
    p=revision_root(cfg)/"R02_REPEATED_SPLITS"
    if not p.is_dir():
        raise FileNotFoundError(p)
    return p

def condition_cfg(cfg, condition):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    return cfg["conditions"][condition]

def data_root(cfg, condition):
    return resolve_existing(condition_cfg(cfg,condition)["all_window_root_candidates"], f"{condition} all-window root")

def qc_path(cfg, condition):
    return resolve_existing(condition_cfg(cfg,condition)["qc_manifest_candidates"], f"{condition} QC manifest")

def phase1_qc_path(cfg, condition, required=True):
    return resolve_existing(condition_cfg(cfg,condition)["phase1_5s_qc_candidates"], f"{condition} 5-s QC manifest", required=required)

def quality_features_path(cfg, condition, required=True):
    return resolve_existing(condition_cfg(cfg,condition)["quality_features_candidates"], f"{condition} quality features", required=required)

def _read_split_file(path):
    d=pd.read_csv(path)
    if "participant_id" in d.columns and "subject_id" not in d.columns:
        d=d.rename(columns={"participant_id":"subject_id"})
    if "split" in d.columns and "role" not in d.columns:
        d=d.rename(columns={"split":"role"})
    return d

def outer_file(cfg, condition):
    p=r02_root(cfg)/f"{condition}_outer_10x5.csv"
    if not p.is_file(): raise FileNotFoundError(p)
    return p

def inner_file(cfg, condition):
    p=r02_root(cfg)/f"{condition}_inner_4fold.csv"
    if not p.is_file(): raise FileNotFoundError(p)
    return p

def participant_file(cfg, condition):
    p=r02_root(cfg)/f"{condition}_participants_used.csv"
    if not p.is_file(): raise FileNotFoundError(p)
    return p

def load_outer(cfg, condition):
    return _read_split_file(outer_file(cfg,condition))

def load_inner(cfg, condition):
    return _read_split_file(inner_file(cfg,condition))

def load_participants(cfg, condition):
    d=pd.read_csv(participant_file(cfg,condition))
    if "participant_id" in d.columns and "subject_id" not in d.columns:
        d=d.rename(columns={"participant_id":"subject_id"})
    return d

def load_qc(cfg, condition):
    q=pd.read_csv(qc_path(cfg,condition))
    need={"subject_id","npz_index","start_sample","qc_status","retained_qc"}
    if not need.issubset(q.columns):
        raise ValueError(f"{condition} QC missing {need-set(q.columns)}")
    if q.duplicated(["subject_id","npz_index"]).any():
        raise ValueError(f"{condition}: duplicate QC identities")
    q["subject_id"]=q.subject_id.astype(str)
    q["retained_qc"]=q.retained_qc.astype(int)
    return q

def common_subjects(cfg, condition, q=None):
    if q is None: q=load_qc(cfg,condition)
    cnt=q.groupby("subject_id").retained_qc.sum()
    ids=sorted(cnt[cnt>0].index.astype(str).tolist())
    exp=int(condition_cfg(cfg,condition)["expected_subjects_common"])
    if len(ids)!=exp:
        raise RuntimeError(f"{condition}: expected {exp} common strict-eligible subjects, got {len(ids)}")
    return ids

def split_ids(cfg, condition, repeat, fold, inner_fold=1, restrict_to_common=True):
    outer=load_outer(cfg,condition)
    inner=load_inner(cfg,condition)

    oq=outer[(outer.repeat==repeat)&(outer.outer_fold==fold)]
    test=oq.loc[oq.role.eq("outer_test") if "outer_test" in set(oq.role.astype(str)) else oq.role.eq("test"),"subject_id"].astype(str).tolist()

    iq=inner[(inner.repeat==repeat)&(inner.outer_fold==fold)&(inner.inner_fold==inner_fold)]
    roles=set(iq.role.astype(str))
    if "inner_train" in roles:
        train=iq.loc[iq.role.eq("inner_train"),"subject_id"].astype(str).tolist()
        val=iq.loc[iq.role.eq("inner_val"),"subject_id"].astype(str).tolist()
    else:
        train=iq.loc[iq.role.eq("train"),"subject_id"].astype(str).tolist()
        val=iq.loc[iq.role.eq("val"),"subject_id"].astype(str).tolist()

    if restrict_to_common:
        allowed=set(common_subjects(cfg,condition))
        train=[x for x in train if x in allowed]
        val=[x for x in val if x in allowed]
        test=[x for x in test if x in allowed]

    if not train or not val or not test:
        raise RuntimeError(f"{condition} repeat={repeat} fold={fold}: empty train/val/test after common-cohort restriction")
    if set(train)&set(val) or set(train)&set(test) or set(val)&set(test):
        raise RuntimeError("Participant leakage in R06 split")
    return train,val,test

def subject_manifest(cfg, condition):
    p=data_root(cfg,condition)/"subject_manifest.csv"
    if not p.is_file(): raise FileNotFoundError(p)
    d=pd.read_csv(p)
    if "participant_id" in d.columns and "subject_id" not in d.columns:
        d=d.rename(columns={"participant_id":"subject_id"})
    if "label" not in d.columns:
        d["label"]=d.subject_id.astype(str).str.startswith("sz").astype(int)
    d["subject_id"]=d.subject_id.astype(str)
    if d.subject_id.duplicated().any(): raise ValueError("Duplicate subject manifest IDs")
    return d

def load_subject_all(cfg, condition, sid):
    root=data_root(cfg,condition)
    p=root/"subjects"/f"{sid}.npz"
    if not p.is_file(): raise FileNotFoundError(p)
    with np.load(p,allow_pickle=False) as z:
        x=z["X"].astype(np.float32)
        starts=z["starts"].astype(np.int64)
        retained=z["retained"].astype(bool) if "retained" in z.files else np.ones(len(x),bool)
        label=int(z["label"]) if "label" in z.files else int(str(sid).startswith("sz"))
        sfreq=float(z["sfreq"]) if "sfreq" in z.files else 128.0
    if x.ndim!=3 or x.shape[1:]!=(19,128):
        raise ValueError(f"{condition} {sid}: bad X shape {x.shape}")
    if len(x)!=len(starts) or len(x)!=len(retained):
        raise ValueError(f"{condition} {sid}: inconsistent arrays")
    if not retained.all():
        raise ValueError(f"{condition} {sid}: expected all-window NPZ")
    if abs(sfreq-128)>1e-6:
        raise ValueError(f"{condition} {sid}: expected 128 Hz, got {sfreq}")
    if not np.isfinite(x).all():
        raise ValueError(f"{condition} {sid}: nonfinite")
    return x,starts,label

def qc_mask_for_subject(q, sid, starts):
    g=q[q.subject_id.eq(str(sid))].sort_values("npz_index")
    idx=g.npz_index.to_numpy(int)
    if len(g)!=len(starts) or not np.array_equal(idx,np.arange(len(idx))):
        raise ValueError(f"QC/NPZ length or index mismatch for {sid}")
    if not np.array_equal(g.start_sample.to_numpy(np.int64),starts):
        raise ValueError(f"QC/NPZ start mismatch for {sid}")
    return g.retained_qc.to_numpy(bool)

def load_subject_policy(cfg, condition, sid, policy, q=None):
    x,starts,label=load_subject_all(cfg,condition,sid)
    if policy=="ALL":
        idx=np.arange(len(x),dtype=np.int64)
        return x,starts,idx,label
    if policy!="STRICT": raise ValueError(policy)
    if q is None:q=load_qc(cfg,condition)
    keep=qc_mask_for_subject(q,sid,starts)
    if not keep.any():
        raise ValueError(f"{condition} {sid}: zero strict windows")
    idx=np.flatnonzero(keep).astype(np.int64)
    return x[keep],starts[keep],idx,label

def seed_all(seed, torch):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def cleanup(torch=None):
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

def normalize(x,mu,sd):
    return np.clip((x-mu[None,:,None])/sd[None,:,None],-12,12).astype(np.float32)

def train_stats(cfg,condition,ids,policy,q,seed):
    rng=np.random.default_rng(seed)
    sums=np.zeros(19,np.float64);ss=np.zeros(19,np.float64);n=0
    for sid in ids:
        x,_,_,_=load_subject_policy(cfg,condition,sid,policy,q)
        take=min(len(x),200)
        ii=rng.choice(len(x),take,replace=False)
        xx=x[ii].astype(np.float64)
        sums+=xx.sum((0,2));ss+=np.square(xx).sum((0,2));n+=len(xx)*128
    mu=sums/n
    sd=np.maximum(np.sqrt(np.maximum(ss/n-mu**2,1e-12)),1e-6)
    return mu.astype(np.float32),sd.astype(np.float32)

def binary_metrics(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float);pred=(p>=.5).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1])
    out={
        "n":int(len(y)),
        "accuracy":float(accuracy_score(y,pred)),
        "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
        "brier":float(brier_score_loss(y,p)),
        "log_loss":float(log_loss(y,np.c_[1-p,p],labels=[0,1])),
        "confusion":cm.tolist()
    }
    out["auroc"]=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    return out

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def model_file(cfg):
    p=Path(cfg["official_repo"])/"src"/"model.py"
    if not p.is_file():raise FileNotFoundError(p)
    return p

def run_dir(cfg,condition,repeat,fold,seed,train_policy):
    return Path(cfg["output_root"])/"01_FACTORIAL"/condition/f"rep{repeat:02d}_fold{fold}_seed{seed}_train{train_policy}"

def quality_dir(cfg,condition,repeat,fold,seed):
    return Path(cfg["output_root"])/"02_QUALITY_ALPHA"/condition/f"rep{repeat:02d}_fold{fold}_seed{seed}"

def threshold_root(cfg,condition):
    return Path(cfg["output_root"])/"03_THRESHOLD_MASKS"/condition

def threshold_eval_dir(cfg,condition,repeat,fold,seed):
    return Path(cfg["output_root"])/"04_THRESHOLD_EVAL"/condition/f"rep{repeat:02d}_fold{fold}_seed{seed}"

def cache_npz_path(rd, role, policy, sid):
    return Path(rd)/"window_predictions"/f"{role}_{policy}"/f"{sid}.npz"

def save_window_prediction(path,prob,index,starts,label):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,prob=np.asarray(prob,np.float32),index=np.asarray(index,np.int64),
                        starts=np.asarray(starts,np.int64),label=np.int8(label))

def load_window_prediction(path):
    with np.load(path,allow_pickle=False) as z:
        return z["prob"].astype(float),z["index"].astype(np.int64),z["starts"].astype(np.int64),int(z["label"])

def paired_tost(d, margin=0.03, alpha=0.05):
    from scipy.stats import t
    d=np.asarray(d,float);n=len(d)
    if n<2: return {"n":n,"equivalent":False}
    mean=float(d.mean());sd=float(d.std(ddof=1));se=sd/math.sqrt(n)
    if se==0:
        p_lower=0.0 if mean>-margin else 1.0
        p_upper=0.0 if mean< margin else 1.0
        ci90=[mean,mean]
    else:
        tlo=(mean+margin)/se
        thi=(mean-margin)/se
        p_lower=float(t.sf(tlo,n-1))
        p_upper=float(t.cdf(thi,n-1))
        q=float(t.ppf(0.95,n-1))
        ci90=[mean-q*se,mean+q*se]
    return {
        "n":n,"mean_difference":mean,"margin":margin,
        "p_lower":p_lower,"p_upper":p_upper,
        "p_tost":max(p_lower,p_upper),
        "ci90_low":float(ci90[0]),"ci90_high":float(ci90[1]),
        "equivalent":bool(max(p_lower,p_upper)<alpha)
    }

def bootstrap_mean_ci(d,draws=5000,seed=2026):
    d=np.asarray(d,float);rng=np.random.default_rng(seed)
    b=d[rng.integers(0,len(d),(draws,len(d)))].mean(1)
    return float(np.quantile(b,.025)),float(np.quantile(b,.975))
