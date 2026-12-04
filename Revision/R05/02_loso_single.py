import argparse
from pathlib import Path
from r05_common import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);ap.add_argument("--task",required=True,choices=TASKS);ap.add_argument("--test-subject",required=True);ap.add_argument("--seed",type=int,required=True);a=ap.parse_args();cfg=load_config(a.config)
    if a.seed not in cfg["model_seeds"]:raise ValueError(a.seed)
    out=Path(cfg["output_root"])/"02_LOSO"/a.task/f"{a.test_subject}_seed{a.seed}"
    if (out/"run_metrics.json").is_file() and (out/"test_subject_predictions.csv").is_file():print("ALREADY COMPLETE",out);return
    ann=load_annotation(cfg,a.task);trids,vaids,teids=loso_ids(cfg,a.task,a.test_subject);tr,va,te=make_dfs(ann,trids,vaids,teids);classes=2 if a.task=="ADFTD_BINARY" else 3
    T,res=train_model(cfg,a.task,tr,va,te,out,a.seed,classes);res.update({"protocol":"LOSO","test_subject":a.test_subject});atomic_json(out/"run_metrics.json",res);print("COMPLETE",out)
if __name__=="__main__":main()
