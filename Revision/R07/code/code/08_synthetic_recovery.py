"""Ground-truth synthetic known-signal recovery experiment on separate participants.
Positive-class synthetic windows contain 10 Hz sinusoid in Ch07 (zero-based 6);
HC-like negative windows are matched noise. Nothing here is clinical EEG.
"""
import argparse,time,torch
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from r07_common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--seed',type=int,default=41);a=p.parse_args()
    cfg=load_cfg(a.config);out=Path(cfg['out_root'])/'07_SYNTHETIC'/f'seed{a.seed}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'DONE.json').is_file():print('ALREADY DONE',out);return
    model_path=Path(cfg["repo"])/"src"/"model.py"
    if not model_path.is_file():raise FileNotFoundError(model_path)
    sys.path.insert(0,str(model_path.parent))
    from model import RNN_EEG
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng=np.random.default_rng(a.seed)
    subjects=150;windows=8;T=128;ch=6;sf=128
    labels=np.tile(np.asarray([0,1],np.int64),subjects//2)
    rng.shuffle(labels)
    X=rng.normal(0.,1.,(subjects,windows,19,T)).astype(np.float32)
    t=np.arange(T)/sf
    for i,y in enumerate(labels):
        if y:
            phases=rng.uniform(0,2*np.pi,size=(windows,1)).astype(np.float32)
            X[i,:,ch,:]+=(2.5*np.sin(2*np.pi*10*t[None,:]+phases)).astype(np.float32)
    ix=np.arange(subjects);rng.shuffle(ix)
    tr=ix[:90];va=ix[90:120];te=ix[120:]
    # Fit normalization only on synthetic training subjects.
    trX=X[tr].reshape(-1,19,T);mu=trX.mean((0,2));sd=trX.std((0,2));sd=np.maximum(sd,1e-6)
    x=norm_raw(X.reshape(-1,19,T),mu,sd).reshape(subjects,windows,19,T)
    model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    logf=out/'progress.log';epochs=int(cfg['analysis']['synthetic_epochs']);best=-1.
    from sklearn.metrics import balanced_accuracy_score,roc_auc_score
    def pred(ids):
        pp=[]
        for i in ids:
            pp.append(float(score_prob(model,x[i],device).mean()))
        return np.asarray(pp)
    for ep in range(1,epochs+1):
        model.train();order=np.repeat(tr,windows);rng.shuffle(order)
        for batch_ids in np.array_split(order,max(1,len(order)//96)):
            xx=[];yy=[]
            for sid in batch_ids:
                win=rng.integers(0,windows);xx.append(x[sid,win]);yy.append(labels[sid])
            xt=torch.as_tensor(np.stack(xx),device=device);yt=torch.as_tensor(np.asarray(yy),device=device,dtype=torch.long)
            opt.zero_grad();loss=torch.nn.functional.cross_entropy(model(xt),yt);loss.backward();opt.step()
        v=pred(va);bacc=balanced_accuracy_score(labels[va],v>=.5)
        if bacc>best+1e-12:
            best=float(bacc);torch.save({'state':model.state_dict(),'epoch':ep},out/'best.pt')
        log(logf,f'epoch {ep}/{epochs} validation_BAcc={bacc:.4f} best={best:.4f}')
        update_progress(out/'PROGRESS.json',epoch=ep,epochs=epochs,validation_bacc=float(bacc))
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['state']);model.eval()
    pp=pred(te)
    from sklearn.metrics import accuracy_score
    metrics={'test_accuracy':float(accuracy_score(labels[te],pp>=.5)),'test_balanced_accuracy':float(balanced_accuracy_score(labels[te],pp>=.5)),'test_auroc':float(roc_auc_score(labels[te],pp))}
    pos=te[labels[te]==1][:6]
    rank_mean=[];rank_ig=[];alpha_scores=[]
    for i in pos:
        scores,mags=score_mean_replacement(model,X[i],mu,sd,device)
        ig=score_integrated_gradients(model,X[i],mu,sd,device,steps=int(cfg['analysis']['ig_steps']))
        rank_mean.append(scores);rank_ig.append(ig)
        for v in score_frequency_occlusion(model,X[i],mu,sd,device):
            if v['channel']==ch:alpha_scores.append(v)
    mm=np.mean(rank_mean,axis=0);gg=np.mean(rank_ig,axis=0)
    write_json(out/'synthetic.json',{'status':'COMPLETE','seed':a.seed,'design':'150 independent synthetic participants, 8 windows each, test=30 participants','injected_channel_zero_based':ch,'injected_frequency_hz':10.,'positive_class_amplitude':2.5,'test':metrics,'known_signal_recovery':{'mean_replacement_top1':int(rank_order(mm)[0]),'integrated_gradients_top1':int(rank_order(gg)[0]),'mean_replacement_ground_truth_rank':int(np.where(rank_order(mm)==ch)[0][0]+1),'integrated_gradients_ground_truth_rank':int(np.where(rank_order(gg)==ch)[0][0]+1)},'mean_replacement_scores':mm.tolist(),'integrated_gradients_scores':gg.tolist(),'frequency_channel_ground_truth':alpha_scores,'interpretation':'Only meaningful if classifier learned synthetic label signal; this is not a clinical biomarker test'})
    write_json(out/'DONE.json',{'status':'COMPLETE','seed':a.seed});log(logf,'SYNTHETIC COMPLETE')
if __name__=='__main__':main()
