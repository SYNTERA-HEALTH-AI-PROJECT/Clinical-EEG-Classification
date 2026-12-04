"""Build channel importance on validation participants ONLY for top-k retraining.
 Test set is never used to choose which channels to remove.
"""
import argparse
from pathlib import Path
import numpy as np
from r07_common import *

def main():
    a=argparse.ArgumentParser();a.add_argument('--config',required=True);a.add_argument('--job-id',type=int,required=True);args=a.parse_args()
    cfg=load_cfg(args.config);r=read_job(cfg,'validation_ranking',args.job_id)
    tr,va,te=partition(cfg,r)
    out=Path(cfg['out_root'])/'03_VALIDATION_RANK'/r['condition']/f"rep{r['repeat']:02d}_fold{r['fold']}_seed{r['seed']}";out.mkdir(parents=True,exist_ok=True)
    if (out/'DONE.json').is_file():print('ALREADY DONE',out);return
    model,mu,sd,device,run,ep=model_and_norm(cfg,r)
    logf=out/'progress.log';log(logf,f'VAL ranking job={args.job_id} {r}')
    scores=[]
    for i,sid in enumerate(va,1):
        X,ix=fixed_windows(cfg,r['condition'],sid,0,int(cfg['analysis']['windows_per_draw']))
        v,m=score_mean_replacement(model,X,mu,sd,device);scores.append(v)
        if i%3==0 or i==len(va):log(logf,f'validation participants {i}/{len(va)}')
    rank=np.mean(scores,axis=0)
    write_json(out/'ranking.json',{'condition':r['condition'],'repeat':r['repeat'],'fold':r['fold'],'seed':r['seed'],'ranking_source':'validation participants only','n_validation_participants':len(va),'scores':rank.tolist(),'ranked_channels_zero_based':rank_order(rank).tolist(),'not_selected_using_test':True})
    write_json(out/'DONE.json',{'status':'COMPLETE','job_id':args.job_id})
    log(logf,'VAL RANK COMPLETE')
if __name__=='__main__':main()
