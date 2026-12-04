import argparse
from pathlib import Path
from r05_common import *
def complete_dirs(root,pattern):
    return sum((d/"run_metrics.json").is_file() and (d/"test_subject_predictions.csv").is_file() for d in root.glob(pattern))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args();cfg=load_config(a.config);root=Path(cfg["output_root"]);ns=len(cfg["model_seeds"])
    print("R03 reference:",(root/"01_R03_REPEATED_CV_REFERENCE/DONE.json").is_file())
    print("LOSO binary:",complete_dirs(root/"02_LOSO/ADFTD_BINARY","*_seed*"),"/",65*ns)
    print("LOSO threeclass:",complete_dirs(root/"02_LOSO/ADFTD_THREECLASS","*_seed*"),"/",88*ns)
    print("Class-balanced:",complete_dirs(root/"03_THREECLASS_CLASS_BALANCED","rep*_fold*_seed*"),"/ 150")
    A=sum((d/"run_metrics.json").is_file() for d in (root/"04_TWO_STAGE").glob("rep*_fold*_seed*/stageA_hc_vs_dementia"));B=sum((d/"run_metrics.json").is_file() for d in (root/"04_TWO_STAGE").glob("rep*_fold*_seed*/stageB_ftd_vs_ad"));C=len(list((root/"04_TWO_STAGE").glob("rep*_fold*_seed*/combined_metrics.json")))
    print("Two-stage A:",A,"/ 150");print("Two-stage B:",B,"/ 150");print("Two-stage combined:",C,"/ 150")
if __name__=="__main__":main()
