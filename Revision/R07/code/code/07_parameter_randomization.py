import argparse,torch
from pathlib import Path
from r07_common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--job-id',required=True,type=int);a=p.parse_args()
    cfg=load_cfg(a.config);jobs=pd.read_csv(Path(__file__).resolve().parents[1]/'jobs'/'R07_parameter_randomization_ASSIGNMENTS.csv')
    q=jobs[jobs.job_id==a.job_id]
    if len(q)!=1:raise ValueError(a.job_id)
    row=q.iloc[0].to_dict();row['repeat']=int(row['repeat']);row['fold']=int(row['fold']);row['seed']=int(row['seed'])
    out=Path(cfg['out_root'])/'06_SANITY_PARAMS'/row['condition']/f"rep{row['repeat']:02d}_fold{row['fold']}_seed{row['seed']}";out.mkdir(parents=True,exist_ok=True)
    if (out/'DONE.json').exists():print('ALREADY DONE',out);return
    model,mu,sd,device,run,ep=model_and_norm(cfg,row)
    _,_,te=partition(cfg,row);sid=sorted(te,key=lambda s:hashseed('test_subset',row['condition'],row['repeat'],row['fold'],s))[0]
    X,_=fixed_windows(cfg,row['condition'],sid,0,int(cfg['analysis']['windows_per_draw']))
    orig=score_integrated_gradients(model,X,mu,sd,device,steps=int(cfg['analysis']['ig_steps']))
    # Fresh independent initialization of the architecture, without any trained weights.
    from model import RNN_EEG
    torch.manual_seed(hashseed('params',row['condition'],row['repeat'],row['fold'],row['seed']))
    randomized=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device).eval()
    rand=score_integrated_gradients(randomized,X,mu,sd,device,steps=int(cfg['analysis']['ig_steps']))
    write_json(out/'sanity.json',{'condition':row['condition'],'participant_id':sid,'repeat':row['repeat'],'fold':row['fold'],'seed':row['seed'],'method':'integrated_gradients','trained_scores':orig.tolist(),'untrained_parameter_randomized_scores':rand.tolist(),'spearman':spearman_scores(orig,rand),'top3_overlap':overlap(orig,rand)})
    write_json(out/'DONE.json',{'status':'COMPLETE'});log(out/'progress.log','PARAMETER RANDOMIZATION COMPLETE')
if __name__=='__main__':main()
