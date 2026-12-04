import argparse,json,sys,traceback,time
from pathlib import Path
import numpy as np
from r07_common import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--job-id',type=int,required=True);a=ap.parse_args()
    cfg=load_cfg(a.config);row=read_job(cfg,'main',a.job_id);cond=row['condition'];tr,va,te=partition(cfg,row)
    out=Path(cfg['out_root'])/'01_MAIN'/cond/f"rep{row['repeat']:02d}_fold{row['fold']}_seed{row['seed']}";out.mkdir(parents=True,exist_ok=True)
    if (out/'DONE.json').exists():print('ALREADY DONE',out,flush=True);return
    logf=out/'progress.log';log(logf,f'R07 MAIN job={a.job_id} {row}')
    model,mu,sd,device,run,epoch=model_and_norm(cfg,row)
    anal=cfg['analysis'];n=int(anal['subjects_per_job']);draws=int(anal['window_draws']);wn=int(anal['windows_per_draw']);step=int(anal['ig_steps'])
    # Identical subject sample across seeds; across repeated folds the membership changes.
    selected=sorted(te,key=lambda s:hashseed('test_subset',cond,row['repeat'],row['fold'],s))[:n]
    write_json(out/'JOB_INFO.json',{'job':row,'selected_test_participants':selected,'R06_checkpoint':str(run),'best_epoch':epoch,'train_count':len(tr),'val_count':len(va),'test_count':len(te),'seed_independent_window_sampling':True})
    processed=0
    for sid in selected:
        result=out/f'{sid}.json'
        if result.is_file():log(logf,f'SKIP finished participant={sid}');processed+=1;continue
        rec={'subject_id':sid,'condition':cond,'repeat':row['repeat'],'fold':row['fold'],'seed':row['seed'],'draws':[]}
        for draw in range(draws):
            tic=time.time();X,indices=fixed_windows(cfg,cond,sid,draw,wn)
            dn,donor=donor_windows(cfg,cond,sid,tr,len(X),draw)
            mean,mag_mean=score_mean_replacement(model,X,mu,sd,device)
            shift,mag_shift=score_shift(model,X,mu,sd,device)
            swap,mag_swap=score_swap(model,X,dn,mu,sd,device)
            ig=score_integrated_gradients(model,X,mu,sd,device,steps=step)
            scores={'mean_replacement':mean,'circular_shift':shift,'cross_participant_swap':swap,'integrated_gradients':ig}
            raw={'draw':draw,'n_windows':len(X),'indices':indices.tolist(),'donor_train_participant':donor,
                 'ranks':{k:v.tolist() for k,v in scores.items()},
                 'input_magnitude':{'mean_replacement':float(mag_mean.mean()),'circular_shift':float(mag_shift.mean()),'cross_participant_swap':float(mag_swap.mean())},
                 'score_magnitude':{k:float(np.asarray(v).mean()) for k,v in scores.items()}}
            if draw==0:
                raw['band_occlusion']=score_frequency_occlusion(model,X,mu,sd,device)
                doses,matched_magnitudes=matched_dose_control(model,X,dn,mu,sd,device)
                raw['matched_dose_scores']=doses
                raw['matched_dose_L1']=matched_magnitudes
                faith={}
                for method,arr in scores.items():
                    faith[method]=faith_curves(model,X,mu,sd,device,rank_order(arr))
                random_curves=[]
                for ri in range(5):
                    rng=np.random.default_rng(hashseed('random_faith',cond,sid,ri))
                    random_curves.append(faith_curves(model,X,mu,sd,device,rng.permutation(19)))
                raw['faithfulness']=faith;raw['random_faithfulness']=random_curves
            rec['draws'].append(raw)
            log(logf,f'{cond} rep={row["repeat"]} fold={row["fold"]} seed={row["seed"]} sid={sid} draw={draw+1}/{draws} elapsed={time.time()-tic:.1f}s')
            update_progress(out/'PROGRESS.json',status='RUNNING',job_id=a.job_id,subject_id=sid,draw=draw+1,draws=draws,completed_participants=processed,total_participants=len(selected))
        write_json(result,rec);processed+=1
        update_progress(out/'PROGRESS.json',status='RUNNING',completed_participants=processed,total_participants=len(selected))
    write_json(out/'DONE.json',{'status':'COMPLETE','job_id':a.job_id,'condition':cond,'n_participants':len(selected),'draws':draws,'methods':['mean_replacement','circular_shift','cross_participant_swap','integrated_gradients'],'uses_R06_checkpoint':str(run)})
    update_progress(out/'PROGRESS.json',status='COMPLETE',completed_participants=processed)
    log(logf,'MAIN JOB COMPLETE')
if __name__=='__main__':main()
