import argparse, json, re
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from r06_common import *

def expected_run_dirs(cfg,condition,train_policy):
    for rep in range(1,11):
        for fold in range(1,6):
            for seed in cfg["model_seeds"]:
                yield rep,fold,seed,run_dir(cfg,condition,rep,fold,seed,train_policy)

def compile_factorial(cfg,out):
    metric_rows=[];pred_rows=[]
    for condition in CONDITIONS:
        expn=int(condition_cfg(cfg,condition)["expected_subjects_common"])
        for train_policy in POLICIES:
            missing=[]
            for rep in range(1,11):
                for seed in cfg["model_seeds"]:
                    for test_policy in POLICIES:
                        frames=[]
                        for fold in range(1,6):
                            rd=run_dir(cfg,condition,rep,fold,seed,train_policy)
                            p=rd/f"test_{test_policy}_subject_predictions.csv"
                            if not p.is_file():
                                missing.append(str(p));continue
                            q=pd.read_csv(p);q["fold"]=fold;frames.append(q)
                        if len(frames)!=5:continue
                        d=pd.concat(frames,ignore_index=True)
                        if d.subject_id.duplicated().any() or len(d)!=expn:
                            raise RuntimeError(f"{condition} {train_policy}/{test_policy} rep{rep} seed{seed}: OOF coverage {len(d)} != {expn}")
                        m=binary_metrics(d.label,d.mean_probability)
                        metric_rows.append(dict(condition=condition,repeat=rep,seed=seed,
                                                train_policy=train_policy,test_policy=test_policy,**m))
                        d["condition"]=condition;d["repeat"]=rep;d["seed"]=seed
                        d["train_policy"]=train_policy;d["test_policy"]=test_policy
                        pred_rows.append(d)
            if missing:
                raise RuntimeError(f"Factorial incomplete; first missing: {missing[:5]}")
    M=pd.DataFrame(metric_rows);P=pd.concat(pred_rows,ignore_index=True)
    M.to_csv(out/"factorial_repeat_seed_metrics.csv",index=False)
    P.to_csv(out/"factorial_participant_predictions.csv",index=False)
    M.groupby(["condition","train_policy","test_policy"])[
        ["accuracy","balanced_accuracy","macro_f1","auroc","brier","log_loss"]
    ].agg(["mean","std"]).to_csv(out/"factorial_summary.csv")
    return M,P

def participant_effect(P,condition,A,B):
    # A/B are (train_policy,test_policy)
    d=P[P.condition.eq(condition)].copy()
    d["correct"]=((d.mean_probability>=.5).astype(int)==d.label.astype(int)).astype(float)
    key=["subject_id","label","repeat","seed"]
    a=d[(d.train_policy.eq(A[0]))&(d.test_policy.eq(A[1]))][key+["correct"]].rename(columns={"correct":"correct_A"})
    b=d[(d.train_policy.eq(B[0]))&(d.test_policy.eq(B[1]))][key+["correct"]].rename(columns={"correct":"correct_B"})
    m=a.merge(b,on=key,validate="one_to_one")
    m["diff"]=m.correct_B-m.correct_A
    return m.groupby(["subject_id","label"],as_index=False)['diff'].mean()

def equivalence_analyses(cfg,P,out):
    comps={
      "test_effect_train_ALL":(("ALL","ALL"),("ALL","STRICT")),
      "test_effect_train_STRICT":(("STRICT","ALL"),("STRICT","STRICT")),
      "train_effect_test_ALL":(("ALL","ALL"),("STRICT","ALL")),
      "train_effect_test_STRICT":(("ALL","STRICT"),("STRICT","STRICT")),
      "combined_STRICT_vs_ALL":(("ALL","ALL"),("STRICT","STRICT"))
    }
    rows=[];effects={}
    for condition in CONDITIONS:
        effects[condition]={}
        for name,(A,B) in comps.items():
            e=participant_effect(P,condition,A,B);effects[condition][name]=e
            t=paired_tost(e["diff"].to_numpy(),float(cfg["equivalence_margin_accuracy"]))
            lo,hi=bootstrap_mean_ci(e["diff"].to_numpy(),int(cfg["bootstrap_draws"]),2026)
            rows.append(dict(condition=condition,comparison=name,
                             cell_A=f"train{A[0]}_test{A[1]}",cell_B=f"train{B[0]}_test{B[1]}",
                             bootstrap95_low=lo,bootstrap95_high=hi,**t))
            e.to_csv(out/f"participant_effect_{condition}_{name}.csv",index=False)
    E=pd.DataFrame(rows);E.to_csv(out/"equivalence_TOST.csv",index=False)

    # Difference-in-differences: combined train+test strict effect, EC minus EO,
    # restricted to participant IDs present in both states.
    ec=effects["ASEEG_EC"]["combined_STRICT_vs_ALL"].rename(columns={"diff":"diff_EC"})
    eo=effects["ASEEG_EO"]["combined_STRICT_vs_ALL"].rename(columns={"diff":"diff_EO"})
    d=ec[["subject_id","diff_EC"]].merge(eo[["subject_id","diff_EO"]],on="subject_id",validate="one_to_one")
    d["difference_in_differences"]=d.diff_EC-d.diff_EO
    lo,hi=bootstrap_mean_ci(d.difference_in_differences.to_numpy(),int(cfg["bootstrap_draws"]),2027)
    rng=np.random.default_rng(2027)
    arr=d.difference_in_differences.to_numpy()
    boots=arr[rng.integers(0,len(arr),(int(cfg["bootstrap_draws"]),len(arr)))].mean(1)
    p=2*min(float(np.mean(boots<=0)),float(np.mean(boots>=0)));p=min(1.0,p)
    did={"n_common_participants":len(d),"mean_difference_in_differences":float(arr.mean()),
         "bootstrap95_low":lo,"bootstrap95_high":hi,"bootstrap_two_sided_p":p,
         "definition":"(STRICT-train/STRICT-test - ALL-train/ALL-test) EC minus the same contrast in EO"}
    d.to_csv(out/"difference_in_differences_participants.csv",index=False)
    atomic_json(out/"difference_in_differences.json",did)
    return E,did

def compile_quality(cfg,out):
    metric_rows=[];pred_rows=[];sel_rows=[]
    for condition in CONDITIONS:
        expn=int(condition_cfg(cfg,condition)["expected_subjects_common"])
        alphas=[float(x) for x in cfg["quality_alphas"]]
        for rep in range(1,11):
            for seed in cfg["model_seeds"]:
                fold_selected=[]
                fold_frames={a:[] for a in alphas};selected_frames=[]
                for fold in range(1,6):
                    qd=quality_dir(cfg,condition,rep,fold,seed)
                    sp=qd/"summary.json"
                    if not sp.is_file():raise RuntimeError(f"Quality incomplete: {sp}")
                    s=json.loads(sp.read_text());sa=float(s["selected_alpha"])
                    fold_selected.append(sa)
                    for a in alphas:
                        p=qd/f"test_alpha{a:g}_subject_predictions.csv"
                        if not p.is_file():raise FileNotFoundError(p)
                        d=pd.read_csv(p);d["fold"]=fold;fold_frames[a].append(d)
                    p=qd/"test_selected_alpha_subject_predictions.csv"
                    d=pd.read_csv(p);d["fold"]=fold;d["selected_alpha"]=sa;selected_frames.append(d)
                    sel_rows.append(dict(condition=condition,repeat=rep,fold=fold,seed=seed,selected_alpha=sa))
                for a,frames in fold_frames.items():
                    d=pd.concat(frames,ignore_index=True)
                    if d.subject_id.duplicated().any() or len(d)!=expn:raise RuntimeError("Quality OOF coverage failure")
                    m=binary_metrics(d.label,d.probability)
                    metric_rows.append(dict(condition=condition,repeat=rep,seed=seed,method=f"alpha_{a:g}",**m))
                    d["condition"]=condition;d["repeat"]=rep;d["seed"]=seed;d["method"]=f"alpha_{a:g}";pred_rows.append(d)
                d=pd.concat(selected_frames,ignore_index=True)
                if d.subject_id.duplicated().any() or len(d)!=expn:raise RuntimeError("Selected-alpha OOF coverage failure")
                m=binary_metrics(d.label,d.probability)
                metric_rows.append(dict(condition=condition,repeat=rep,seed=seed,method="validation_selected",**m))
                d["condition"]=condition;d["repeat"]=rep;d["seed"]=seed;d["method"]="validation_selected";pred_rows.append(d)
    M=pd.DataFrame(metric_rows);P=pd.concat(pred_rows,ignore_index=True);S=pd.DataFrame(sel_rows)
    M.to_csv(out/"quality_repeat_seed_metrics.csv",index=False);P.to_csv(out/"quality_participant_predictions.csv",index=False);S.to_csv(out/"quality_selected_alpha_by_fold.csv",index=False)
    M.groupby(["condition","method"])[["accuracy","balanced_accuracy","macro_f1","auroc","brier","log_loss"]].agg(["mean","std"]).to_csv(out/"quality_summary.csv")

    # Equivalence of validation-selected weighting vs uniform alpha=0.
    eq=[]
    for condition in CONDITIONS:
        d=P[P.condition.eq(condition)].copy();d["correct"]=((d.probability>=.5).astype(int)==d.label).astype(float)
        a=d[d.method.eq("alpha_0")][["subject_id","label","repeat","seed","correct"]].rename(columns={"correct":"a"})
        b=d[d.method.eq("validation_selected")][["subject_id","label","repeat","seed","correct"]].rename(columns={"correct":"b"})
        x=a.merge(b,on=["subject_id","label","repeat","seed"],validate="one_to_one");x["diff"]=x.b-x.a
        e=x.groupby(["subject_id","label"],as_index=False)['diff'].mean()
        t=paired_tost(e["diff"],float(cfg["equivalence_margin_accuracy"]));lo,hi=bootstrap_mean_ci(e["diff"],int(cfg["bootstrap_draws"]),2030)
        eq.append(dict(condition=condition,comparison="validation_selected_vs_alpha0",bootstrap95_low=lo,bootstrap95_high=hi,**t))
    pd.DataFrame(eq).to_csv(out/"quality_equivalence_TOST.csv",index=False)
    return M,P,S

def compile_threshold(cfg,out):
    rows=[];preds=[]
    pairs=[(float(a),float(b)) for a,b in cfg["threshold_pairs"]]
    for condition in CONDITIONS:
        for rep in range(1,11):
            for seed in cfg["model_seeds"]:
                frames=[]
                for fold in range(1,6):
                    p=threshold_eval_dir(cfg,condition,rep,fold,seed)/"threshold_subject_predictions.csv"
                    if not p.is_file():raise RuntimeError(f"Threshold eval incomplete: {p}")
                    d=pd.read_csv(p);d["fold"]=fold;frames.append(d)
                D=pd.concat(frames,ignore_index=True)
                # Common subject set across all threshold pairs in this repeat-seed.
                sets=[]
                for pair,g in D.groupby(["ptp_threshold_uV","jump_threshold_uV"]):
                    sets.append(set(g.loc[g.available.eq(1),"subject_id"].astype(str)))
                common=set.intersection(*sets) if sets else set()
                for (ptp,jump),g in D.groupby(["ptp_threshold_uV","jump_threshold_uV"]):
                    ga=g[g.available.eq(1)]
                    ma=binary_metrics(ga.label,ga.probability)
                    gc=g[g.subject_id.astype(str).isin(common)]
                    mc=binary_metrics(gc.label,gc.probability)
                    rows.append(dict(condition=condition,repeat=rep,seed=seed,ptp_threshold_uV=ptp,jump_threshold_uV=jump,
                                     analysis="available_case",n_common_across_pairs=len(common),**ma))
                    rows.append(dict(condition=condition,repeat=rep,seed=seed,ptp_threshold_uV=ptp,jump_threshold_uV=jump,
                                     analysis="common_across_thresholds",n_common_across_pairs=len(common),**mc))
                D["condition"]=condition;D["repeat"]=rep;D["seed"]=seed;preds.append(D)
    M=pd.DataFrame(rows);P=pd.concat(preds,ignore_index=True)
    M.to_csv(out/"threshold_repeat_seed_metrics.csv",index=False);P.to_csv(out/"threshold_participant_predictions.csv",index=False)
    M.groupby(["condition","analysis","ptp_threshold_uV","jump_threshold_uV"])[
        ["accuracy","balanced_accuracy","macro_f1","auroc","brier","log_loss","n"]
    ].agg(["mean","std"]).to_csv(out/"threshold_summary.csv")
    return M,P

def plots(F,Q,T,out):
    # Factorial balanced accuracy.
    s=F.groupby(["condition","train_policy","test_policy"]).balanced_accuracy.mean().reset_index()
    for condition in CONDITIONS:
        g=s[s.condition.eq(condition)].copy()
        labels=[f"Train {r.train_policy}\\nTest {r.test_policy}" for r in g.itertuples()]
        fig,ax=plt.subplots(figsize=(7,4.5));ax.bar(labels,g.balanced_accuracy*100)
        ax.set_ylim(0,100);ax.set_ylabel("Balanced accuracy (%)");ax.set_title(f"{condition}: train-by-test QC factorial")
        fig.tight_layout();fig.savefig(out/f"{condition}_factorial_bacc.png",dpi=300,bbox_inches="tight");fig.savefig(out/f"{condition}_factorial_bacc.pdf",bbox_inches="tight");plt.close(fig)

    # Alpha curves.
    for condition in CONDITIONS:
        g=Q[(Q.condition.eq(condition)) & Q.method.str.startswith("alpha_")].copy()
        g["alpha"]=g.method.str.replace("alpha_","",regex=False).astype(float)
        s=g.groupby("alpha").agg(brier=("brier","mean"),accuracy=("accuracy","mean")).reset_index()
        fig,ax=plt.subplots(figsize=(6,4.2));ax.plot(s.alpha,s.brier,marker="o")
        ax.set_xlabel("Alpha");ax.set_ylabel("Mean test Brier score");ax.set_title(f"{condition}: QC-weighting alpha curve")
        fig.tight_layout();fig.savefig(out/f"{condition}_alpha_brier.png",dpi=300,bbox_inches="tight");fig.savefig(out/f"{condition}_alpha_brier.pdf",bbox_inches="tight");plt.close(fig)

    # Threshold grid heatmap, common-cohort BAcc.
    for condition in CONDITIONS:
        g=T[(T.condition.eq(condition)) & T.analysis.eq("common_across_thresholds")]
        s=g.groupby(["ptp_threshold_uV","jump_threshold_uV"]).balanced_accuracy.mean().unstack()
        fig,ax=plt.subplots(figsize=(6.2,4.8));im=ax.imshow(s.to_numpy()*100,aspect="auto")
        ax.set_xticks(range(len(s.columns)),[str(int(x)) for x in s.columns]);ax.set_yticks(range(len(s.index)),[str(int(x)) for x in s.index])
        ax.set_xlabel("Jump threshold (uV)");ax.set_ylabel("Peak-to-peak threshold (uV)");ax.set_title(f"{condition}: threshold sensitivity BAcc (%)")
        for i in range(len(s.index)):
            for j in range(len(s.columns)):ax.text(j,i,f"{100*s.iloc[i,j]:.1f}",ha="center",va="center")
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/f"{condition}_threshold_grid.png",dpi=300,bbox_inches="tight");fig.savefig(out/f"{condition}_threshold_grid.pdf",bbox_inches="tight");plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args();cfg=load_config(a.config)
    out=Path(cfg["output_root"])/"06_FINAL";out.mkdir(parents=True,exist_ok=True)
    F,P=compile_factorial(cfg,out)
    E,D=equivalence_analyses(cfg,P,out)
    Q,QP,QS=compile_quality(cfg,out)
    T,TP=compile_threshold(cfg,out)
    plots(F,Q,T,out)
    atomic_json(out/"R06_STATUS.json",{"status":"COMPLETE","factorial_rows":len(F),"quality_rows":len(Q),"threshold_rows":len(T),
                                      "equivalence_margin_accuracy":cfg["equivalence_margin_accuracy"],
                                      "quality_selection_metric":cfg["quality_selection_metric"]})
    print("R06 FINAL COMPLETE",out)
if __name__=="__main__":main()
