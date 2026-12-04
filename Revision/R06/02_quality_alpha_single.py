import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from r06_common import *

FEATURES=[
 "log_median_rms","log_p95_rms","log_median_peak_to_peak",
 "log_median_abs_temporal_diff","log_max_to_median_rms",
 "log_max_diff_to_typical_diff","relative_low_dynamic_channel_fraction",
 "exact_flat_step_fraction","nonfinite_fraction"
]

def pool(p,q,alpha):
    p=np.asarray(p,float);q=np.asarray(q,float)
    if alpha==0:w=np.ones_like(q)
    else:w=np.maximum(np.clip(q,0,1),1e-3)**float(alpha)
    w=w/w.sum()
    return float(np.dot(w,p))

def score_subjects(rows):
    d=pd.DataFrame(rows)
    m=binary_metrics(d.label,d.probability)
    return d,m

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--condition",required=True,choices=CONDITIONS)
    ap.add_argument("--repeat",type=int,choices=range(1,11),required=True)
    ap.add_argument("--fold",type=int,choices=range(1,6),required=True)
    ap.add_argument("--seed",type=int,required=True)
    a=ap.parse_args();cfg=load_config(a.config)
    if a.seed not in cfg["model_seeds"]:raise ValueError(a.seed)

    rd=run_dir(cfg,a.condition,a.repeat,a.fold,a.seed,"STRICT")
    if not (rd/"DONE.json").is_file():
        raise FileNotFoundError(f"STRICT factorial run incomplete: {rd}")

    out=quality_dir(cfg,a.condition,a.repeat,a.fold,a.seed);out.mkdir(parents=True,exist_ok=True)
    if (out/"DONE.json").is_file():
        print("ALREADY COMPLETE",out);return

    q=load_qc(cfg,a.condition)
    ft=pd.read_csv(quality_features_path(cfg,a.condition))
    need={"subject_id","npz_index","start_sample",*FEATURES}
    if not need.issubset(ft.columns):raise ValueError(f"Quality feature file missing {need-set(ft.columns)}")
    if ft.duplicated(["subject_id","npz_index"]).any():raise ValueError("Duplicate feature rows")

    assess=q[q.qc_status.ne("UNASSESSED")].merge(
        ft[["subject_id","npz_index","start_sample"]+FEATURES],
        on=["subject_id","npz_index","start_sample"],how="left",validate="one_to_one"
    )
    if assess[FEATURES].isna().any().any():raise ValueError("QC-feature join has missing values")

    trids,vaids,teids=split_ids(cfg,a.condition,a.repeat,a.fold,1,True)
    train=assess[assess.subject_id.isin(trids)].copy()
    y=train.qc_status.eq("KEEP_AUDITED").astype(int).to_numpy()
    cnt=train.subject_id.value_counts()
    sw=1.0/train.subject_id.map(cnt).to_numpy(float)
    sw*=len(sw)/sw.sum()

    clf=Pipeline([
        ("imp",SimpleImputer(strategy="median")),
        ("sc",StandardScaler()),
        ("lr",LogisticRegression(C=1.0,solver="lbfgs",max_iter=300,random_state=2026))
    ])
    clf.fit(train[FEATURES].to_numpy(float),y,lr__sample_weight=sw)

    alphas=[float(x) for x in cfg["quality_alphas"]]
    selection=str(cfg.get("quality_selection_metric","brier")).lower()
    if selection not in {"brier","log_loss"}:raise ValueError(selection)

    role_data={}
    curve=[]
    for role,ids in [("val",vaids),("test",teids)]:
        bags={}
        for sid in ids:
            p,ix,starts,label=load_window_prediction(cache_npz_path(rd,role,"STRICT",sid))
            ff=assess[(assess.subject_id.eq(sid)) & assess.qc_status.eq("KEEP_AUDITED")].sort_values("npz_index")
            if len(ff)!=len(p) or not np.array_equal(ff.npz_index.to_numpy(int),ix) or not np.array_equal(ff.start_sample.to_numpy(np.int64),starts):
                raise ValueError(f"Strict prediction/quality alignment mismatch: {sid}")
            qs=clf.predict_proba(ff[FEATURES].to_numpy(float))[:,1]
            bags[sid]=(p,qs,label)

        role_rows={}
        for alpha in alphas:
            rows=[dict(subject_id=s,label=bags[s][2],probability=pool(bags[s][0],bags[s][1],alpha))
                  for s in ids]
            d,m=score_subjects(rows)
            role_rows[alpha]=d
            curve.append(dict(role=role,alpha=alpha,**m))
        role_data[role]=role_rows

    curve_df=pd.DataFrame(curve)
    val_curve=curve_df[curve_df.role.eq("val")].copy()
    selected=float(val_curve.sort_values([selection,"alpha"],ascending=[True,True]).iloc[0].alpha)

    for role in ["val","test"]:
        for alpha,d in role_data[role].items():
            d.to_csv(out/f"{role}_alpha{alpha:g}_subject_predictions.csv",index=False)

    curve_df.to_csv(out/"alpha_curve_metrics.csv",index=False)
    role_data["test"][selected].to_csv(out/"test_selected_alpha_subject_predictions.csv",index=False)
    selected_metrics=binary_metrics(
        role_data["test"][selected].label,
        role_data["test"][selected].probability
    )

    atomic_json(out/"summary.json",{
        "status":"COMPLETE","condition":a.condition,"repeat":a.repeat,"fold":a.fold,"seed":a.seed,
        "model_source":"STRICT-trained factorial model",
        "alphas":alphas,"selection_metric":selection,"selected_alpha":selected,
        "test_selected_metrics":selected_metrics,
        "quality_model":"train-participant-only logistic QC-label proxy with equal total participant weight",
        "test_used_for_alpha_selection":False
    })
    atomic_json(out/"DONE.json",{"status":"COMPLETE"})
    print(f"COMPLETE {a.condition} rep={a.repeat} fold={a.fold} seed={a.seed} selected_alpha={selected}")
if __name__=="__main__":main()
