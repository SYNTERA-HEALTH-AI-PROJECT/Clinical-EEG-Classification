import argparse
from pathlib import Path
from r06_common import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args();cfg=load_config(a.config)
    for condition in CONDITIONS:
        for tp in POLICIES:
            n=sum((run_dir(cfg,condition,r,f,s,tp)/"DONE.json").is_file() for r in range(1,11) for f in range(1,6) for s in cfg["model_seeds"])
            print(f"Factorial {condition} train={tp}: {n}/150")
        q=sum((quality_dir(cfg,condition,r,f,s)/"DONE.json").is_file() for r in range(1,11) for f in range(1,6) for s in cfg["model_seeds"])
        print(f"Quality alpha {condition}: {q}/150")
        print(f"Threshold masks {condition}:",(threshold_root(cfg,condition)/"DONE.json").is_file())
        t=sum((threshold_eval_dir(cfg,condition,r,f,s)/"DONE.json").is_file() for r in range(1,11) for f in range(1,6) for s in cfg["model_seeds"])
        print(f"Threshold eval {condition}: {t}/150")
    print("Final:",(Path(cfg["output_root"])/"06_FINAL/R06_STATUS.json").is_file())
if __name__=="__main__":main()
