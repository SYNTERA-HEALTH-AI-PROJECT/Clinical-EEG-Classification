import argparse, json, random, sys, hashlib, math
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss

def seed_all(seed, torch):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def metric_dict(y,p):
    y=np.asarray(y,int); p=np.asarray(p,float); pred=(p>=.5).astype(int)
    out={
        'n':int(len(y)), 'accuracy':float(accuracy_score(y,pred)),
        'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
        'brier':float(brier_score_loss(y,p)),
        'confusion':confusion_matrix(y,pred,labels=[0,1]).tolist(),
    }
    out['auroc']=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepared',type=Path,required=True)
    ap.add_argument('--official-repo',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--epochs',type=int,default=80)
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--lr',type=float,default=5e-4)
    ap.add_argument('--num-workers',type=int,default=2)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    import torch
    from torch.utils.data import Dataset,DataLoader
    import torch.nn.functional as F
    modelpy=a.official_repo/'src'/'model.py'
    if not modelpy.is_file(): raise FileNotFoundError(modelpy)
    sys.path.insert(0,str(modelpy.parent))
    from model import RNN_EEG
    seed_all(a.seed,torch)
    ann=pd.read_csv(a.prepared/'annot_all_hc-ad.csv')
    split=pd.read_csv(a.prepared/'phase15_author_binary_subject_split.csv')
    role=dict(zip(split.subject_id,split.split)); ann['role']=ann.original_rec.map(role)
    if ann.role.isna().any() or ann.groupby('original_rec').role.nunique().max()!=1: raise AssertionError('split/leakage error')
    tr=ann[ann.role=='train'].reset_index(drop=True); va=ann[ann.role=='val'].reset_index(drop=True); te=ann[ann.role=='test'].reset_index(drop=True)
    if (tr.original_rec.nunique(),va.original_rec.nunique(),te.original_rec.nunique())!=(38,13,14): raise AssertionError('subject counts')
    class DS(Dataset):
        def __init__(self,df,aug=False): self.df=df; self.aug=aug
        def __len__(self): return len(self.df)
        def __getitem__(self,i):
            r=self.df.iloc[i]; x=np.load(a.prepared/'data'/r.crop_file,allow_pickle=False).astype(np.float32,copy=True)
            if x.shape!=(19,500) or not np.isfinite(x).all(): raise ValueError(f'bad crop {r.crop_file} {x.shape}')
            x=x-x.mean(axis=1,keepdims=True)
            sd=float(x.std()); x=x/(sd if sd>=1e-8 else 1.)
            if self.aug:
                if random.random()>0.5: x=np.flip(x,axis=1).copy()
                if random.random()>0.5: np.random.shuffle(x)
                if random.random()>0.5:
                    ix=np.random.choice(np.arange(x.shape[1]),replace=False,size=int(x.shape[1]*.2)); x[:,ix]=0
            return torch.from_numpy(np.ascontiguousarray(x)), int(r.label), str(r.original_rec)
    def loader(df,aug=False,shuffle=False):
        kw=dict(batch_size=a.batch_size,shuffle=shuffle,num_workers=a.num_workers,pin_memory=torch.cuda.is_available(),drop_last=shuffle)
        if a.num_workers>0: kw.update(persistent_workers=True,prefetch_factor=2)
        return DataLoader(DS(df,aug),**kw)
    trdl=loader(tr,True,True); vadl=loader(va); tedl=loader(te)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
    n_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr,weight_decay=1e-8); sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.98)
    def pred_subject(loader):
        model.eval(); rows=[]
        with torch.inference_mode():
            for x,y,s in loader:
                p=torch.softmax(model(x.to(device)),1)[:,1].cpu().numpy(); yy=y.numpy()
                rows += [(str(si),int(yi),float(pi)) for si,yi,pi in zip(s,yy,p)]
        d=pd.DataFrame(rows,columns=['subject_id','y_true','p_ad'])
        q=d.groupby('subject_id',sort=True).agg(y_true=('y_true','first'),p_ad=('p_ad','mean'),n_windows=('p_ad','size'),majority_p_ad=('p_ad',lambda z:float(np.mean(z>=.5)))).reset_index()
        return q
    def pred_segment(loader):
        model.eval(); ys=[]; ps=[]
        with torch.inference_mode():
            for x,y,_ in loader:
                p=torch.softmax(model(x.to(device)),1)[:,1].cpu().numpy(); ys.extend(y.numpy().tolist()); ps.extend(p.tolist())
        return np.asarray(ys,int),np.asarray(ps,float)
    hist=[]; best=-1; best_b=-1; start=1
    state_path=a.out/'resume_state.pt'
    if a.resume and state_path.exists():
        st=torch.load(state_path,map_location=device,weights_only=False); model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); hist=st['hist']; best=st['best']; best_b=st['best_b']; start=st['epoch']+1
        random.setstate(st['py_rng']); np.random.set_state(st['np_rng']); torch.set_rng_state(st['torch_rng'].cpu())
        if torch.cuda.is_available() and st.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(st['cuda_rng'])
        print('Resuming seed',a.seed,'from epoch',start,flush=True)
    for ep in range(start,a.epochs+1):
        model.train(); ls=0.; seen=0
        for x,y,_ in trdl:
            opt.zero_grad(set_to_none=True); z=model(x.to(device)); loss=F.cross_entropy(z,y.to(device)); loss.backward(); opt.step(); ls+=float(loss.item())*len(y); seen+=len(y)
        sched.step()
        vsub=pred_subject(vadl); vm=metric_dict(vsub.y_true,vsub.p_ad)
        vseg_y,vseg_p=pred_segment(vadl); vseg=metric_dict(vseg_y,vseg_p)
        hist.append({'seed':a.seed,'epoch':ep,'train_loss':ls/max(seen,1),'val_subject_macro_f1':vm['macro_f1'],'val_subject_bacc':vm['balanced_accuracy'],'val_subject_accuracy':vm['accuracy'],'val_segment_accuracy':vseg['accuracy'],'lr':opt.param_groups[0]['lr']})
        improved=vm['macro_f1']>best+1e-12 or (abs(vm['macro_f1']-best)<=1e-12 and vm['balanced_accuracy']>best_b+1e-12)
        if improved:
            best=vm['macro_f1'];best_b=vm['balanced_accuracy'];torch.save({'model':model.state_dict(),'epoch':ep,'val_subject':vm},a.out/'best_subject_val.pt')
        torch.save({'model':model.state_dict(),'epoch':ep},a.out/'last.pt')
        torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'sched':sched.state_dict(),'hist':hist,'best':best,'best_b':best_b,'epoch':ep,'py_rng':random.getstate(),'np_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},state_path)
        pd.DataFrame(hist).to_csv(a.out/'training_history.csv',index=False)
        print(f'seed={a.seed} epoch={ep:02d} loss={ls/max(seen,1):.4f} valSubF1={vm["macro_f1"]:.4f} valSegAcc={vseg["accuracy"]:.4f}',flush=True)
    # sealed test: evaluated only now, for two prespecified checkpoint rules
    outrows=[]; reports={}
    for ckname,fn in [('last','last.pt'),('best_subject_val','best_subject_val.pt')]:
        st=torch.load(a.out/fn,map_location=device,weights_only=False); model.load_state_dict(st['model'])
        q=pred_subject(tedl); q['seed']=a.seed; q['checkpoint_rule']=ckname; q.to_csv(a.out/f'test_subject_predictions_{ckname}.csv',index=False)
        yseg,pseg=pred_segment(tedl)
        reports[ckname]={'checkpoint_epoch':int(st['epoch']),'mean':metric_dict(q.y_true,q.p_ad),'majority':metric_dict(q.y_true,q.majority_p_ad),'segment':metric_dict(yseg,pseg)}
    report={'status':'COMPLETE_PHASE16_ALIGNED_SEED','scope':'Independent reconstruction on public ds004504 derivatives; official architecture and author-style train augmentation/settings; sealed test; NOT exact author crops',
            'seed':a.seed,'epochs':a.epochs,'batch_size':a.batch_size,'lr':a.lr,'weight_decay':1e-8,'scheduler_gamma':.98,'train_windows':len(tr),'val_windows':len(va),'test_windows':len(te),'n_params':n_params,
            'augmentation':{'time_reverse_p':.5,'electrode_shuffle_p':.5,'time_mask_p':.5,'time_mask_fraction':.2},
            'official_model_sha256':hashlib.sha256(modelpy.read_bytes()).hexdigest(),'test_seen_during_training':False,'reports':reports}
    (a.out/'seed_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    if state_path.exists(): state_path.unlink()
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
