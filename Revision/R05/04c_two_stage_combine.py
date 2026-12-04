import argparse
from pathlib import Path
import pandas as pd
from r05_common import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);ap.add_argument("--repeat",type=int,choices=range(1,11),required=True);ap.add_argument("--fold",type=int,choices=range(1,6),required=True);ap.add_argument("--seed",type=int,required=True);a=ap.parse_args();cfg=load_config(a.config)
    base=Path(cfg["output_root"])/"04_TWO_STAGE"/f"rep{a.repeat:02d}_fold{a.fold}_seed{a.seed}";A=base/"stageA_hc_vs_dementia/test_subject_predictions.csv";B=base/"stageB_ftd_vs_ad/test_subject_predictions.csv"
    if not A.is_file() or not B.is_file():raise FileNotFoundError((A,B))
    x=pd.read_csv(A)[["participant_id","y_original","p0","p1"]].rename(columns={"p0":"p_hc","p1":"p_dem"});y=pd.read_csv(B)[["participant_id","p0","p1"]].rename(columns={"p0":"p_ftd_cond","p1":"p_ad_cond"});q=x.merge(y,on="participant_id",validate="one_to_one")
    q["p0"]=q.p_hc;q["p1"]=q.p_dem*q.p_ftd_cond;q["p2"]=q.p_dem*q.p_ad_cond;s=q[["p0","p1","p2"]].sum(1);q[["p0","p1","p2"]]=q[["p0","p1","p2"]].div(s,axis=0);q=q.rename(columns={"y_original":"y"})
    P=q[["p0","p1","p2"]].to_numpy();m=multiclass_metrics(q.y,P);m["ad_ftd_pairwise_auroc"]=ad_ftd_pairwise_auc(q.y,P);q.to_csv(base/"combined_test_predictions.csv",index=False);atomic_json(base/"combined_metrics.json",{"status":"COMPLETE","repeat":a.repeat,"fold":a.fold,"seed":a.seed,**m});print("COMPLETE",base)
if __name__=="__main__":main()
