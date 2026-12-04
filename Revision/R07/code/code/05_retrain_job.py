import argparse
from pathlib import Path
from r07_common import *
from r07_retrain import retrain

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--job-id',type=int,required=True);a=p.parse_args()
    cfg=load_cfg(a.config);row=read_job(cfg,'retraining',a.job_id)
    out=Path(cfg['out_root'])/'04_RETRAIN'/row['condition']/f"rep{row['repeat']:02d}_fold{row['fold']}_seed{row['seed']}"/row['mode']
    retrain(cfg,row,row['mode'],out)
if __name__=='__main__':main()
