import argparse
from pathlib import Path
import numpy as np,pandas as pd
from r06_common import *

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True);ap.add_argument("--condition",required=True,choices=CONDITIONS)
    ap.add_argument("--repeat",type=int,choices=range(1,11),required=True)
    ap.add_argument("--fold",type=int,choices=range(1,6),required=True);ap.add_argument("--seed",type=int,required=True)
    a=ap.parse_args();cfg=load_config(a.config)
    rd=run_dir(cfg,a.condition,a.repeat,a.fold,a.seed,"ALL")
    if not (rd/"DONE.json").is_file():raise FileNotFoundError(f"ALL-trained factorial run incomplete: {rd}")
    masks=threshold_root(cfg,a.condition)
    if not (masks/"DONE.json").is_file():raise FileNotFoundError("Run 03_build_threshold_masks.py first")
    out=threshold_eval_dir(cfg,a.condition,a.repeat,a.fold,a.seed);out.mkdir(parents=True,exist_ok=True)
    if (out/"DONE.json").is_file():print("ALREADY COMPLETE",out);return
    _,_,teids=split_ids(cfg,a.condition,a.repeat,a.fold,1,True)

    allmask=load_qc(cfg,a.condition)
    records=[];preds=[]
    for ptp,jump in cfg["threshold_pairs"]:
        mf=pd.read_csv(masks/f"threshold_ptp{int(ptp)}_jump{int(jump)}.csv")
        for sid in teids:
            p,ix,starts,label=load_window_prediction(cache_npz_path(rd,"test","ALL",sid))
            g=mf[mf.subject_id.astype(str).eq(str(sid))].sort_values("npz_index")
            if len(g)!=len(p) or not np.array_equal(g.npz_index.to_numpy(int),ix):
                raise ValueError(f"Threshold/prediction alignment mismatch {sid}")
            keep=g.retained_qc.to_numpy(bool)
            if keep.any():
                prob=float(p[keep].mean());n=int(keep.sum());available=1
            else:
                prob=np.nan;n=0;available=0
            preds.append(dict(subject_id=sid,label=label,ptp_threshold_uV=ptp,jump_threshold_uV=jump,
                              probability=prob,n_windows=n,available=available))
        d=pd.DataFrame(preds)
    P=pd.DataFrame(preds);P.to_csv(out/"threshold_subject_predictions.csv",index=False)
    for (ptp,jump),g in P.groupby(["ptp_threshold_uV","jump_threshold_uV"]):
        gg=g[g.available.eq(1)]
        m=binary_metrics(gg.label,gg.probability) if len(gg) else {}
        records.append(dict(ptp_threshold_uV=ptp,jump_threshold_uV=jump,n_available=len(gg),**m))
    pd.DataFrame(records).to_csv(out/"threshold_metrics.csv",index=False)
    atomic_json(out/"DONE.json",{"status":"COMPLETE","condition":a.condition,"repeat":a.repeat,"fold":a.fold,"seed":a.seed})
    print("COMPLETE",out)
if __name__=="__main__":main()
