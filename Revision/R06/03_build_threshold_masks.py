import argparse
from pathlib import Path
import numpy as np,pandas as pd
from r06_common import *

def map_mask(epochs,segments,ptp_thr,jump_thr):
    ep=epochs.copy()
    # Flat criterion is kept fixed from the original audit.
    flat=ep.reason.astype(str).str.contains("flat",case=False,na=False)
    ep["new_keep"]=(ep.max_ptp_uV.astype(float)<=ptp_thr)&(ep.max_jump_uV.astype(float)<=jump_thr)&(~flat)
    ep["start_sample"]=(pd.to_numeric(ep.start_sec)*128).round().astype(np.int64)
    ep["end_sample"]=ep.start_sample+5*128
    rows=[]
    for sid,g in segments.groupby("subject_id",sort=False):
        e=ep[ep.subject_id.astype(str).eq(str(sid))].sort_values("start_sample")
        intervals=list(e[["start_sample","end_sample","new_keep"]].itertuples(index=False,name=None))
        for r in g.sort_values("npz_index").itertuples(index=False):
            st=int(r.start_sample);en=st+128
            ov=[(int(lo),int(hi),bool(k)) for lo,hi,k in intervals if lo<en and hi>st]
            cur=st
            for lo,hi,_ in sorted(ov):
                if lo>cur:break
                cur=max(cur,min(en,hi))
                if cur>=en:break
            covered=cur>=en
            keep=covered and bool(ov) and all(x[2] for x in ov)
            status="KEEP_AUDITED" if keep else ("UNASSESSED" if not covered else "REJECT_THRESHOLD")
            rows.append(dict(subject_id=str(sid),npz_index=int(r.npz_index),start_sample=st,
                             label=int(r.label),qc_status=status,retained_qc=int(keep),
                             ptp_threshold_uV=float(ptp_thr),jump_threshold_uV=float(jump_thr)))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);ap.add_argument("--condition",required=True,choices=CONDITIONS);a=ap.parse_args()
    cfg=load_config(a.config);out=threshold_root(cfg,a.condition);out.mkdir(parents=True,exist_ok=True)
    ep=pd.read_csv(phase1_qc_path(cfg,a.condition));seg=pd.read_csv(data_root(cfg,a.condition)/"segment_manifest.csv")
    if "condition" in ep.columns:
        wanted="EC" if a.condition=="ASEEG_EC" else "EO"
        ep=ep[ep.condition.astype(str).str.upper().eq(wanted)].copy()
    if "condition" in seg.columns:
        wanted="EC" if a.condition=="ASEEG_EC" else "EO"
        seg=seg[seg.condition.astype(str).str.upper().eq(wanted)].copy()
    for c in ["subject_id","start_sec","reason","max_ptp_uV","max_jump_uV"]:
        if c not in ep.columns:raise ValueError(f"5-s QC missing {c}")
    for c in ["subject_id","npz_index","start_sample","label"]:
        if c not in seg.columns:raise ValueError(f"segment manifest missing {c}")

    baseline_official=load_qc(cfg,a.condition).sort_values(["subject_id","npz_index"]).reset_index(drop=True)
    summary=[]
    for ptp,jump in cfg["threshold_pairs"]:
        m=map_mask(ep,seg,float(ptp),float(jump)).sort_values(["subject_id","npz_index"]).reset_index(drop=True)
        fn=out/f"threshold_ptp{int(ptp)}_jump{int(jump)}.csv";m.to_csv(fn,index=False)
        elig=m.groupby("subject_id").retained_qc.sum().gt(0)
        summary.append(dict(ptp_threshold_uV=ptp,jump_threshold_uV=jump,total_windows=len(m),
                            retained_windows=int(m.retained_qc.sum()),eligible_subjects=int(elig.sum())))
        if float(ptp)==300.0 and float(jump)==150.0:
            if len(m)!=len(baseline_official):raise RuntimeError("Baseline threshold coverage mismatch")
            if not np.array_equal(m.retained_qc.to_numpy(int),baseline_official.retained_qc.to_numpy(int)):
                bad=int(np.sum(m.retained_qc.to_numpy(int)!=baseline_official.retained_qc.to_numpy(int)))
                raise RuntimeError(f"300/150 reconstructed mask differs from official mapped QC in {bad} windows")
            print("VERIFIED: reconstructed 300/150 mask exactly matches official mapped QC.")
    pd.DataFrame(summary).to_csv(out/"threshold_mask_summary.csv",index=False)
    atomic_json(out/"DONE.json",{"status":"COMPLETE","condition":a.condition,"pairs":len(cfg["threshold_pairs"])})
    print("COMPLETE",out)
if __name__=="__main__":main()
