import argparse
from pathlib import Path
import pandas as pd
from r05_common import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args();cfg=load_config(a.config);out=Path(cfg["output_root"])/"01_R03_REPEATED_CV_REFERENCE";out.mkdir(parents=True,exist_ok=True)
    rows=[];preds=[]
    for task in TASKS:
        root=Path(cfg["r03_results_root"])/task
        files=sorted(p for p in root.rglob("test_subject_predictions.csv") if "participant_disjoint" in str(p))
        if not files:raise FileNotFoundError(root)
        d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True).rename(columns={"y_true":"y"})
        for (rep,seed),g in d.groupby(["repeat","seed"]):
            if g.participant_id.duplicated().any():raise RuntimeError(f"{task} duplicate OOF participant")
            if task=="ADFTD_BINARY":m=binary_metrics(g.y,g.p1);pair=None
            else:
                P=g[["p0","p1","p2"]].to_numpy();m=multiclass_metrics(g.y,P);pair=ad_ftd_pairwise_auc(g.y,P)
            rows.append({"task":task,"repeat":rep,"seed":seed,**m,"ad_ftd_pairwise_auroc":pair})
        preds.append(d.assign(task=task))
    R=pd.DataFrame(rows);R.to_csv(out/"R03_ADFTD_repeated_cv_metrics.csv",index=False);pd.concat(preds,ignore_index=True).to_csv(out/"R03_ADFTD_repeated_cv_predictions.csv",index=False)
    R.groupby("task")[["accuracy","balanced_accuracy","macro_f1","auroc","ad_ftd_pairwise_auroc"]].agg(["mean","std"]).to_csv(out/"R03_ADFTD_repeated_cv_summary.csv")
    atomic_json(out/"DONE.json",{"status":"COMPLETE","note":"R03 participant-disjoint 10x5x3 reused; no retraining."});print("COMPLETE",out)
if __name__=="__main__":main()
