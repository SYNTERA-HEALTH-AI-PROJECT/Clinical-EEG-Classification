"""Separate expensive SHAP expected-gradients convergence job.
 Uses train-only EEG windows as background. Reports 32/128/512 sample stability.
 Does not assume SHAP values are disease-related biomarkers.
"""
import argparse, time
from pathlib import Path
import numpy as np
from r07_common import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--job-id',type=int,required=True);a=ap.parse_args()
    cfg=load_cfg(a.config);row=read_job(cfg,'shap',a.job_id);cond=row['condition']
    tr,va,te=partition(cfg,row);ana=cfg['analysis'];out=Path(cfg['out_root'])/'02_SHAP'/cond/f"rep{row['repeat']:02d}_fold{row['fold']}_seed{row['seed']}";out.mkdir(parents=True,exist_ok=True)
    if (out/'DONE.json').exists():print('ALREADY DONE',out,flush=True);return
    logf=out/'progress.log';log(logf,f'SHAP START job={a.job_id} {row}')
    try:
        import shap,torch
    except ImportError as e:raise RuntimeError('Install shap in Colab: pip install shap') from e
    model,mu,sd,device,run,ep=model_and_norm(cfg,row)
    # SHAP explains a scalar positive-class probability; output shape N x 1.
    class PositiveClass(torch.nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,x):return self.m(x).softmax(1)[:,1:2]
    wrapper=PositiveClass(model).eval()
    selected=sorted(te,key=lambda s:hashseed('test_subset',cond,row['repeat'],row['fold'],s))[:int(ana['shap_subjects_per_job'])]
    bg=[]
    tids=sorted(tr,key=lambda s:hashseed('shap_train_bg',cond,row['repeat'],row['fold'],s))
    for sid in tids:
        xx,_=fixed_windows(cfg,cond,sid,0,1);bg.append(xx[0]);
        if len(bg)>=int(ana['shap_bg_windows']):break
    background=torch.as_tensor(norm_raw(np.stack(bg),mu,sd),device=device)
    explainer=shap.GradientExplainer(wrapper,background)
    (out/'partials').mkdir(exist_ok=True)
    for sid in selected:
        p=out/f'{sid}.json'
        if p.is_file():log(logf,f'SKIP {sid}');continue
        X,indices=fixed_windows(cfg,cond,sid,0,int(ana['shap_windows']))
        tensor=torch.as_tensor(norm_raw(X,mu,sd),device=device)
        vals={}
        for ns in ana['shap_nsamples']:
            cache=out/'partials'/f'{sid}_nsamples{ns}.json'
            if cache.is_file():
                vals[str(ns)]=json.loads(cache.read_text());log(logf,f'REUSED SHAP partial {sid} {ns}');continue
            ts=time.time();v=explainer.shap_values(tensor,nsamples=int(ns),rseed=hashseed('SHAP',cond,sid,row['repeat'],row['fold'],row['seed'])%2**31)
            if isinstance(v,list):
                if len(v)!=1:raise RuntimeError('SHAP produced unexpected output list: '+str(len(v)))
                v=v[0]
            v=np.asarray(v)
            if v.shape==(len(X),19,128,1):v=v[...,0]
            if v.shape!=(len(X),19,128):raise RuntimeError(f'Unexpected SHAP shape {v.shape}')
            score=np.mean(np.abs(v),axis=(0,2))
            vals[str(ns)]={'rank_scores':score.tolist(),'mean_abs_attribution':float(np.abs(v).mean()),'elapsed_seconds':time.time()-ts}
            write_json(cache,vals[str(ns)])
            log(logf,f'SHAP {cond} {sid} nsamples={ns} time={time.time()-ts:.1f}s')
            update_progress(out/'PROGRESS.json',status='RUNNING',subject_id=sid,nsamples=int(ns))
        pairs={}
        keys=[str(x) for x in ana['shap_nsamples']]
        for akey,bkey in [('32','128'),('128','512'),('32','512')]:
            if akey in vals and bkey in vals:
                q=vals[akey]['rank_scores'];r=vals[bkey]['rank_scores'];pairs[f'{akey}_vs_{bkey}']={'spearman':spearman_scores(q,r),'top3_overlap':overlap(q,r,3)}
        write_json(p,{'condition':cond,**row,'participant_id':sid,'input_indices':indices.tolist(),'n_background_windows':len(bg),'background_source':'train_participants_only','shap_method':'shap.GradientExplainer / expected gradients','values':vals,'convergence':pairs})
    write_json(out/'DONE.json',{'status':'COMPLETE','job_id':a.job_id,'subjects':selected})
    update_progress(out/'PROGRESS.json',status='COMPLETE');log(logf,'SHAP JOB COMPLETE')
if __name__=='__main__':main()
