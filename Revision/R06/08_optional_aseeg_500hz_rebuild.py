import argparse, json, re
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
import h5py
from scipy.signal import iirnotch, filtfilt, butter, sosfiltfilt, resample_poly
from r06_common import *

FS_IN=500
FS_OUT=128
CHANNELS=19

def read_19ch_numeric(path):
    path=Path(path);arrays=[]
    if h5py.is_hdf5(path):
        with h5py.File(path,"r") as h:
            def visit(name,obj):
                if isinstance(obj,h5py.Dataset):
                    try:
                        x=np.asarray(obj[()])
                        if np.issubdtype(x.dtype,np.number) and x.ndim==2:arrays.append((name,x))
                    except Exception:pass
            h.visititems(visit)
    else:
        d=loadmat(path)
        for k,v in d.items():
            if k.startswith("__"):continue
            x=np.asarray(v)
            if np.issubdtype(x.dtype,np.number) and x.ndim==2:arrays.append((k,x))
    good=[]
    for k,x in arrays:
        if x.shape[0]==CHANNELS and x.shape[1]>FS_IN*10:good.append((k,x))
        elif x.shape[1]==CHANNELS and x.shape[0]>FS_IN*10:good.append((k,x.T))
    if len(good)!=1:
        raise RuntimeError(f"{path}: expected one unambiguous 19-channel numeric array, found {[ (k,x.shape) for k,x in good ]}")
    return np.asarray(good[0][1],dtype=np.float32),good[0][0]

def condition_sid(path):
    p=Path(path);sid=re.sub(r"\s+","",p.stem).lower();parts=[x.lower() for x in p.parts]
    cond="EC" if "ec" in parts else ("EO" if "eo" in parts else None)
    if cond is None:raise ValueError(f"No EC/EO directory in {p}")
    if sid.startswith("sz"):label=1;diagnosis="SZ"
    elif sid.startswith("n"):label=0;diagnosis="HC"
    else:raise ValueError(f"Unknown subject ID {sid}")
    return sid,cond,label,diagnosis

def preprocess(x):
    b,a=iirnotch(50.0,30.0,FS_IN)
    y=filtfilt(b,a,x,axis=1)
    sos=butter(4,[1.0,45.0],btype="bandpass",fs=FS_IN,output="sos")
    y=sosfiltfilt(sos,y,axis=1)
    y=resample_poly(y,FS_OUT,FS_IN,axis=1)
    return np.asarray(y,dtype=np.float32)

def qc5(y,sid,diagnosis,condition):
    win=5*FS_OUT;n=y.shape[1]//win;rows=[]
    for i in range(n):
        e=y[:,i*win:(i+1)*win]
        max_ptp=float(np.ptp(e,axis=1).max())
        max_jump=float(np.abs(np.diff(e,axis=1)).max())
        flat=bool((e.std(axis=1)<0.05).any())
        keep=(max_ptp<=300.0) and (max_jump<=150.0) and (not flat)
        reason="retained" if keep else ";".join([x for x,b in [("ptp",max_ptp>300),("flat",flat),("jump",max_jump>150)] if b])
        quality=float(np.exp(-0.5*(max_ptp/300.0)**2-0.5*(max_jump/150.0)**2))
        rows.append(dict(subject_id=sid,diagnosis=diagnosis,condition=condition,epoch_index=i,start_sec=i*5,
                         retained=keep,reason=reason,max_ptp_uV=max_ptp,max_jump_uV=max_jump,
                         descriptive_quality=quality))
    return rows

def map_qc(q5,seg):
    q=q5.copy();q["start_sample"]=(q.start_sec*FS_OUT).round().astype(np.int64);q["end_sample"]=q.start_sample+5*FS_OUT
    rows=[]
    for sid,g in seg.groupby("subject_id",sort=False):
        e=q[q.subject_id.eq(sid)].sort_values("start_sample")
        intervals=list(e[["start_sample","end_sample","retained"]].itertuples(index=False,name=None))
        for r in g.sort_values("npz_index").itertuples(index=False):
            st=int(r.start_sample);en=st+128
            ov=[(int(lo),int(hi),bool(k)) for lo,hi,k in intervals if lo<en and hi>st]
            cur=st
            for lo,hi,_ in sorted(ov):
                if lo>cur:break
                cur=max(cur,min(en,hi))
                if cur>=en:break
            covered=cur>=en;keep=covered and bool(ov) and all(x[2] for x in ov)
            status="KEEP_AUDITED" if keep else ("UNASSESSED" if not covered else "REJECT_PHASE1")
            rows.append(dict(subject_id=sid,npz_index=int(r.npz_index),start_sample=st,label=int(r.label),
                             qc_status=status,retained_qc=int(keep),overlap_old_epochs=len(ov)))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True)
    ap.add_argument("--condition",choices=["ASEEG_EC","ASEEG_EO"],required=True);ap.add_argument("--raw-root",default="")
    a=ap.parse_args();cfg=load_config(a.config)
    raw=Path(a.raw_root) if a.raw_root else resolve_existing(cfg["raw500_root_candidates"],"ASEEG 500-Hz raw root",required=False)
    out=Path(cfg["output_root"])/"08_OPTIONAL_500HZ_REBUILD"/a.condition;out.mkdir(parents=True,exist_ok=True)
    if raw is None or not raw.is_dir():
        atomic_json(out/"STATUS.json",{"status":"SKIPPED","reason":"500-Hz ASEEG source root not available"});print("SKIPPED");return

    wanted="EC" if a.condition=="ASEEG_EC" else "EO";source=[];segs=[];subs=[];q5rows=[]
    for file in sorted(raw.rglob("*.mat")):
        try:sid,cond,label,diagnosis=condition_sid(file)
        except Exception:continue
        if cond!=wanted:continue
        x,key=read_19ch_numeric(file);y=preprocess(x)
        n=(y.shape[1]-128)//64+1
        X=np.stack([y[:,i*64:i*64+128] for i in range(n)]).astype(np.float32);starts=np.arange(n,dtype=np.int64)*64
        dest=out/"all_windows"/"subjects"/f"{sid}.npz";dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,X=X,retained=np.ones(n,bool),starts=starts,label=np.int8(label),sfreq=np.float32(128))
        subs.append(dict(subject_id=sid,label=label,n_retained=n))
        segs.extend(dict(subject_id=sid,npz_index=i,start_sample=int(st),label=label,retained=1) for i,st in enumerate(starts))
        q5rows.extend(qc5(y,sid,diagnosis,cond))
        source.append(dict(subject_id=sid,condition=cond,label=label,source=str(file),source_array_key=key,
                           input_samples=x.shape[1],output_samples=y.shape[1],input_fs=500,output_fs=128))
    if not source:raise RuntimeError(f"No {wanted} 500-Hz MAT files rebuilt under {raw}")
    sm=pd.DataFrame(subs);sg=pd.DataFrame(segs);q5=pd.DataFrame(q5rows);qm=map_qc(q5,sg)
    sm.to_csv(out/"all_windows/subject_manifest.csv",index=False);sg.to_csv(out/"all_windows/segment_manifest.csv",index=False)
    q5.to_csv(out/"phase1_5s_qc.csv",index=False);qm.to_csv(out/"qc_mapped_segment_manifest.csv",index=False)
    pd.DataFrame(source).to_csv(out/"rebuild_source_manifest.csv",index=False)
    atomic_json(out/"STATUS.json",{"status":"COMPLETE","condition":a.condition,"subjects":len(source),
      "preprocessing":"50-Hz notch -> 1-45 Hz 4th-order Butterworth -> resample 500->128",
      "qc":"5-s 300-uV peak-to-peak, 150-uV max jump, 0.05-uV flat-channel SD; exact-overlap mapping to 1-s windows",
      "all_window_root":str(out/"all_windows"),"qc_manifest":str(out/"qc_mapped_segment_manifest.csv"),
      "phase1_5s_qc":str(out/"phase1_5s_qc.csv"),
      "note":"Treat as a separate source-rebuild replication; verify source identity and channel order before interpretation."})
    print("COMPLETE",out)
if __name__=="__main__":main()
