import argparse,csv,subprocess,sys
from pathlib import Path

def row_by_id(path,job_id):
    with open(path,newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        if int(r["job_id"])==job_id:return r
    raise ValueError(f"job_id {job_id} not found in {path}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pkg",required=True)
    ap.add_argument("--config",required=True)
    ap.add_argument("--stage",choices=["factorial","quality","threshold"],required=True)
    ap.add_argument("--job-id",type=int,required=True)
    a=ap.parse_args()
    pkg=Path(a.pkg)
    if a.stage=="factorial":
        r=row_by_id(pkg/"R06_FACTORIAL_ASSIGNMENTS.csv",a.job_id)
        cmd=[sys.executable,"-u",str(pkg/"01_factorial_single.py"),"--config",a.config,
             "--condition",r["condition"],"--repeat",r["repeat"],"--fold",r["fold"],
             "--seed",r["seed"],"--train-policy",r["train_policy"]]
    elif a.stage=="quality":
        r=row_by_id(pkg/"R06_QUALITY_ALPHA_ASSIGNMENTS.csv",a.job_id)
        cmd=[sys.executable,"-u",str(pkg/"02_quality_alpha_single.py"),"--config",a.config,
             "--condition",r["condition"],"--repeat",r["repeat"],"--fold",r["fold"],"--seed",r["seed"]]
    else:
        r=row_by_id(pkg/"R06_THRESHOLD_EVAL_ASSIGNMENTS.csv",a.job_id)
        cmd=[sys.executable,"-u",str(pkg/"04_threshold_eval_single.py"),"--config",a.config,
             "--condition",r["condition"],"--repeat",r["repeat"],"--fold",r["fold"],"--seed",r["seed"]]
    print("RUNNING:", " ".join(cmd),flush=True)
    subprocess.run(cmd,check=True)
if __name__=="__main__":main()
