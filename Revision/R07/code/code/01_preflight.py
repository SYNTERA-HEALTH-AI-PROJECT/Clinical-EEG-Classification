import argparse,sys,subprocess,json
from pathlib import Path
from r07_common import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--setup-repo',action='store_true');args=ap.parse_args()
    cfg=load_cfg(args.config);repo=Path(cfg['repo'])
    if args.setup_repo:
        if not (repo/'.git').is_dir():
            repo.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run(['git','clone',cfg['official_repo_url'],str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'fetch','origin',cfg['official_commit']],check=True)
        subprocess.run(['git','-C',str(repo),'checkout','--detach',cfg['official_commit']],check=True)
    r06=resolve_r06(cfg)
    rows=[]
    import torch
    for cond in TASKS:
        m=subject_info(cfg,cond)
        row={'condition':cond,'repeat':1,'fold':1,'seed':2026}
        train,val,test=partition(cfg,row)
        model,mu,sd,device,run,epoch=model_and_norm(cfg,row)
        x=load_bag(cfg,cond,test[0]);p=score_prob(model,norm_raw(x[:2],mu,sd),device)
        if p.shape!=(2,) or not np.isfinite(p).all():raise RuntimeError('Model inference failed')
        rows.append({'condition':cond,'subjects':len(m),'train':len(train),'val':len(val),'test':len(test),'checkpoint':str(run),'checkpoint_best_epoch':epoch,'test_bag_shape':list(x.shape),'model_sha256':sha256file(repo/'src'/'model.py'),'preflight_probabilities':p.tolist()})
        print(f'PASS {cond}: subjects={len(m)}, train/val/test={len(train)}/{len(val)}/{len(test)}, device={device}, model={run}',flush=True)
    out=Path(cfg['out_root'])/'00_PREFLIGHT';write_json(out/'PREFLIGHT.json',{'status':'PASS','r06_root':str(r06),'conditions':rows,'analysis_config':cfg['analysis']});print('PREFLIGHT PASS',out)
if __name__=='__main__':main()
