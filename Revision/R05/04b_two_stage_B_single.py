import argparse
from pathlib import Path
from r05_common import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);ap.add_argument("--repeat",type=int,choices=range(1,11),required=True);ap.add_argument("--fold",type=int,choices=range(1,6),required=True);ap.add_argument("--seed",type=int,required=True);a=ap.parse_args();cfg=load_config(a.config)
    out=Path(cfg["output_root"])/"04_TWO_STAGE"/f"rep{a.repeat:02d}_fold{a.fold}_seed{a.seed}"/"stageB_ftd_vs_ad"
    if (out/"run_metrics.json").is_file() and (out/"test_subject_predictions.csv").is_file():print("ALREADY COMPLETE",out);return
    ann=load_annotation(cfg,"ADFTD_THREECLASS");trids,vaids,teids=split_ids(cfg,"ADFTD_THREECLASS",a.repeat,a.fold,1);tr,va,te=make_dfs(ann,trids,vaids,teids);tr=tr[tr.label.isin([1,2])].reset_index(drop=True);va=va[va.label.isin([1,2])].reset_index(drop=True)
    T,res=train_model(cfg,"ADFTD_THREECLASS",tr,va,te,out,a.seed,2,target_map={1:0,2:1},allow_unmapped_test=True);res.update({"condition":"two_stage_B_FTD_vs_AD","repeat":a.repeat,"fold":a.fold});atomic_json(out/"run_metrics.json",res);print("COMPLETE",out)
if __name__=="__main__":main()
