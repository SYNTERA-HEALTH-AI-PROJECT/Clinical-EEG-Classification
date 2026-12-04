import argparse, json
from pathlib import Path
from r06_common import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args()
    cfg=load_config(a.config)
    out=Path(cfg["output_root"])/"00_PREFLIGHT";out.mkdir(parents=True,exist_ok=True)
    summary={}
    for condition in CONDITIONS:
        root=data_root(cfg,condition);q=load_qc(cfg,condition);sm=subject_manifest(cfg,condition)
        common=common_subjects(cfg,condition,q)
        all_ids=sorted(sm.subject_id.astype(str).tolist())
        exp_all=int(condition_cfg(cfg,condition)["expected_subjects_all"])
        if len(all_ids)!=exp_all:raise RuntimeError(f"{condition}: all subjects {len(all_ids)} != {exp_all}")
        # Full identity/alignment check.
        total=0;strict=0
        for sid in all_ids:
            x,starts,label=load_subject_all(cfg,condition,sid)
            keep=qc_mask_for_subject(q,sid,starts)
            total+=len(x);strict+=int(keep.sum())
        # Split preflight for all 50 repeat/fold pairs.
        split_rows=[]
        for rep in range(1,11):
            for fold in range(1,6):
                tr,va,te=split_ids(cfg,condition,rep,fold,1,True)
                split_rows.append(dict(condition=condition,repeat=rep,fold=fold,
                                       train=len(tr),val=len(va),test=len(te)))
        pd.DataFrame(split_rows).to_csv(out/f"{condition}_split_counts.csv",index=False)
        summary[condition]=dict(
            root=str(root),qc_manifest=str(qc_path(cfg,condition)),
            all_subjects=len(all_ids),common_subjects=len(common),
            all_windows=total,strict_windows=strict,
            zero_strict_subjects=sorted(set(all_ids)-set(common)),
            phase1_5s_qc=str(phase1_qc_path(cfg,condition,required=False)),
            quality_features=str(quality_features_path(cfg,condition,required=False))
        )
        print(condition, json.dumps(summary[condition],indent=2))
    atomic_json(out/"PREFLIGHT.json",{"status":"PASS","conditions":summary})
    print("R06 PREFLIGHT PASS")
if __name__=="__main__":main()
