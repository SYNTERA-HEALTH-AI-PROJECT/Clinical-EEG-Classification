import argparse
from pathlib import Path
from r07_common import *
from r07_retrain import retrain

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--job-id',type=int,required=True);a=p.parse_args()
    cfg=load_cfg(a.config);row=read_job(cfg,'label_random',a.job_id)
    out=Path(cfg['out_root'])/'05_SANITY_LABEL'/row['condition']/f"rep{row['repeat']:02d}_fold{row['fold']}_seed{row['seed']}"
    retrain(cfg,row,'label_random',out,epochs=int(cfg['analysis']['label_random_epochs']))
if __name__=='__main__':main()
