import argparse,re
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from r05_common import *

def compile_repeated(files,three=True):
    frames=[]
    for p in files:
        m=re.search(r"rep(\d+)_fold(\d+)_seed(\d+)",str(p))
        if not m:continue
        rep,fold,seed=map(int,m.groups());q=pd.read_csv(p);q["repeat"]=rep;q["fold"]=fold;q["seed"]=seed;frames.append(q)
    D=pd.concat(frames,ignore_index=True);rows=[]
    for (rep,seed),g in D.groupby(["repeat","seed"]):
        if g.participant_id.duplicated().any():raise RuntimeError("duplicate OOF participant")
        if three:
            yy=g.y_model if "y_model" in g else g.y;P=g[["p0","p1","p2"]].to_numpy();m=multiclass_metrics(yy,P);pair=ad_ftd_pairwise_auc(yy,P)
        else:
            yy=g.y_model if "y_model" in g else g.y;m=binary_metrics(yy,g.p1);pair=None
        rows.append({"repeat":rep,"seed":seed,**m,"ad_ftd_pairwise_auroc":pair})
    return D,pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args();cfg=load_config(a.config);root=Path(cfg["output_root"]);out=root/"05_FINAL";out.mkdir(parents=True,exist_ok=True);records=[]

    ref=root/"01_R03_REPEATED_CV_REFERENCE/R03_ADFTD_repeated_cv_metrics.csv"
    if ref.is_file():
        r=pd.read_csv(ref)
        for task,g in r.groupby("task"):
            records.append({"condition":"standard_repeated_CV_R03","task":task,"accuracy":g.accuracy.mean(),"balanced_accuracy":g.balanced_accuracy.mean(),"macro_f1":g.macro_f1.mean(),"auroc":g.auroc.mean(),"ad_ftd_pairwise_auroc":g.ad_ftd_pairwise_auroc.mean() if g.ad_ftd_pairwise_auroc.notna().any() else np.nan,"n_evaluations":len(g)})

    for task in TASKS:
        fs=list((root/"02_LOSO"/task).glob("*_seed*/test_subject_predictions.csv"))
        if fs:
            frames=[]
            for p in fs:
                q=pd.read_csv(p);q["seed"]=int(re.search(r"_seed(\d+)",p.parent.name).group(1));frames.append(q)
            D=pd.concat(frames,ignore_index=True)
            if task=="ADFTD_BINARY":
                Q=D.groupby(["participant_id","y_original"],as_index=False).p1.mean();m=binary_metrics(Q.y_original,Q.p1);pair=np.nan
            else:
                Q=D.groupby(["participant_id","y_original"],as_index=False)[["p0","p1","p2"]].mean();P=Q[["p0","p1","p2"]].to_numpy();m=multiclass_metrics(Q.y_original,P);pair=ad_ftd_pairwise_auc(Q.y_original,P)
            Q.to_csv(out/f"{task}_LOSO_three_seed_ensemble_predictions.csv",index=False);records.append({"condition":"LOSO_three_seed_ensemble","task":task,**m,"ad_ftd_pairwise_auroc":pair,"n_evaluations":len(Q)})

    fs=list((root/"03_THREECLASS_CLASS_BALANCED").glob("rep*_fold*_seed*/test_subject_predictions.csv"))
    if fs:
        D,R=compile_repeated(fs,True);D.to_csv(out/"class_balanced_predictions.csv",index=False);R.to_csv(out/"class_balanced_repeat_seed_metrics.csv",index=False)
        records.append({"condition":"threeclass_class_balanced","task":"ADFTD_THREECLASS","accuracy":R.accuracy.mean(),"balanced_accuracy":R.balanced_accuracy.mean(),"macro_f1":R.macro_f1.mean(),"auroc":R.auroc.mean(),"ad_ftd_pairwise_auroc":R.ad_ftd_pairwise_auroc.mean(),"n_evaluations":len(R)})

    fs=list((root/"04_TWO_STAGE").glob("rep*_fold*_seed*/combined_test_predictions.csv"))
    if fs:
        frames=[]
        for p in fs:
            rep,fold,seed=map(int,re.search(r"rep(\d+)_fold(\d+)_seed(\d+)",p.parent.name).groups());q=pd.read_csv(p);q["repeat"]=rep;q["fold"]=fold;q["seed"]=seed;frames.append(q)
        D=pd.concat(frames,ignore_index=True);rows=[]
        for (rep,seed),g in D.groupby(["repeat","seed"]):
            if g.participant_id.duplicated().any():raise RuntimeError("duplicate OOF participant two-stage")
            P=g[["p0","p1","p2"]].to_numpy();m=multiclass_metrics(g.y,P);pair=ad_ftd_pairwise_auc(g.y,P);rows.append({"repeat":rep,"seed":seed,**m,"ad_ftd_pairwise_auroc":pair})
        R=pd.DataFrame(rows);D.to_csv(out/"two_stage_predictions.csv",index=False);R.to_csv(out/"two_stage_repeat_seed_metrics.csv",index=False);records.append({"condition":"threeclass_two_stage","task":"ADFTD_THREECLASS","accuracy":R.accuracy.mean(),"balanced_accuracy":R.balanced_accuracy.mean(),"macro_f1":R.macro_f1.mean(),"auroc":R.auroc.mean(),"ad_ftd_pairwise_auroc":R.ad_ftd_pairwise_auroc.mean(),"n_evaluations":len(R)})

    S=pd.DataFrame(records);S.to_csv(out/"R05_summary.csv",index=False)
    for metric in ["balanced_accuracy","auroc","ad_ftd_pairwise_auroc"]:
        g=S[S[metric].notna()].copy()
        if not len(g):continue
        fig,ax=plt.subplots(figsize=(8,4.8));ax.barh((g.task+" | "+g.condition),g[metric]);ax.set_xlim(0,1);ax.set_xlabel(metric.replace("_"," ").title());ax.set_title("R05 "+metric.replace("_"," "));fig.tight_layout();fig.savefig(out/f"R05_{metric}.png",dpi=300,bbox_inches="tight");fig.savefig(out/f"R05_{metric}.pdf",bbox_inches="tight");plt.close(fig)
    atomic_json(out/"R05_STATUS.json",{"status":"COMPILED","rows":len(S)});print(S.to_string(index=False));print("OUTPUT",out)
if __name__=="__main__":main()
