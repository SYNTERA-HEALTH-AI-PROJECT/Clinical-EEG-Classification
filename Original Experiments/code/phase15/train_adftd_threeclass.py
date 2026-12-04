
import argparse,json,random,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score,confusion_matrix,log_loss

def seed_all(seed,torch):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def metric_dict(y,P):
    y=np.asarray(y,int);P=np.asarray(P,float);yh=P.argmax(1)
    out={'n':int(len(y)),'accuracy':float(accuracy_score(y,yh)),
         'balanced_accuracy':float(balanced_accuracy_score(y,yh)),
         'macro_f1':float(f1_score(y,yh,average='macro',zero_division=0)),
         'confusion':confusion_matrix(y,yh,labels=[0,1,2]).tolist(),
         'log_loss':float(log_loss(y,P,labels=[0,1,2]))}
    try:out['macro_ovr_auroc']=float(roc_auc_score(y,P,multi_class='ovr',average='macro',labels=[0,1,2]))
    except Exception:out['macro_ovr_auroc']=None
    return out

def analytical_complexity(in_ch=19,L=500,first=64,hidden=16,out_classes=3):
    l1=(L-10)//10+1;l2c=(L-5)//5+1;l2=(l2c-2)//2+1;l3c=(L-2)//2+1;l3=(l3c-5)//5+1
    if not(l1==l2==l3):return {'MACs':None,'FLOPs_2perMAC':None}
    conv=l1*first*in_ch*10+l2c*first*in_ch*5+l3c*first*in_ch*2
    lstm=l1*4*((first*3)*hidden+hidden*hidden)+l1*4*(hidden*hidden+hidden*hidden)
    linear=hidden*16+16*out_classes
    mac=conv+lstm+linear
    return {'MACs':int(mac),'FLOPs_2perMAC':int(2*mac)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--official-repo',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--epochs',type=int,default=80);ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--lr',type=float,default=5e-4);ap.add_argument('--num-workers',type=int,default=2);ap.add_argument('--resume',action='store_true')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import torch
    from torch.utils.data import Dataset,DataLoader
    import torch.nn.functional as F
    sys.path.insert(0,str(a.official_repo/'src'));from model import RNN_EEG
    seed_all(a.seed,torch)

    ann=pd.read_csv(a.prepared/'annot_all_hc-ftd-ad.csv');split=pd.read_csv(a.prepared/'phase17_author_threeclass_subject_split.csv')
    role=dict(zip(split.subject_id,split.split));ann['role']=ann.original_rec.map(role)
    if ann.role.isna().any():raise RuntimeError('split mapping failed')
    tr=ann[ann.role.eq('train')].reset_index(drop=True);va=ann[ann.role.eq('val')].reset_index(drop=True);te=ann[ann.role.eq('test')].reset_index(drop=True)
    if (tr.original_rec.nunique(),va.original_rec.nunique(),te.original_rec.nunique())!=(51,18,19):raise RuntimeError('Expected 51/18/19 subject split')
    if set(tr.original_rec)&set(va.original_rec) or set(tr.original_rec)&set(te.original_rec) or set(va.original_rec)&set(te.original_rec):raise RuntimeError('SUBJECT LEAKAGE')

    class DS(Dataset):
        def __init__(self,df,aug=False):self.df=df;self.aug=aug
        def __len__(self):return len(self.df)
        def __getitem__(self,i):
            r=self.df.iloc[i];x=np.load(a.prepared/'data'/r.crop_file,allow_pickle=False).astype(np.float32,copy=True)
            if x.shape!=(19,500) or not np.isfinite(x).all():raise RuntimeError(f'bad crop {r.crop_file}')
            x=x-x.mean(axis=1,keepdims=True);sd=float(x.std());x=x/(sd if sd>=1e-8 else 1.)
            if self.aug:
                if random.random()>.5:x=np.flip(x,axis=1).copy()
                if random.random()>.5:np.random.shuffle(x)
                if random.random()>.5:
                    ix=np.random.choice(np.arange(500),replace=False,size=100);x[:,ix]=0
            return torch.from_numpy(np.ascontiguousarray(x)),int(r.label),str(r.original_rec)

    def loader(df,aug=False,shuffle=False):
        kw=dict(batch_size=a.batch_size,shuffle=shuffle,num_workers=a.num_workers,pin_memory=torch.cuda.is_available(),drop_last=shuffle)
        if a.num_workers>0:kw.update(persistent_workers=True,prefetch_factor=2)
        return DataLoader(DS(df,aug),**kw)

    trdl=loader(tr,True,True);vadl=loader(va);tedl=loader(te)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=3).to(device)
    n_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr,weight_decay=1e-8);sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.98)

    def pred_subject(dl):
        model.eval();rows=[]
        with torch.inference_mode():
            for x,y,s in dl:
                P=torch.softmax(model(x.to(device)),1).cpu().numpy()
                for si,yi,pi in zip(s,y.numpy(),P):rows.append((str(si),int(yi),*map(float,pi)))
        d=pd.DataFrame(rows,columns=['subject_id','y_true','p_hc','p_ftd','p_ad'])
        q=d.groupby('subject_id',sort=True).agg(y_true=('y_true','first'),p_hc=('p_hc','mean'),p_ftd=('p_ftd','mean'),p_ad=('p_ad','mean'),n_windows=('y_true','size')).reset_index()
        d['cls']=d[['p_hc','p_ftd','p_ad']].to_numpy().argmax(1)
        for k,name in enumerate(['vote_hc','vote_ftd','vote_ad']):
            fr=d.groupby('subject_id').cls.apply(lambda x,k=k:float(np.mean(np.asarray(x)==k)));q[name]=q.subject_id.map(fr)
        return q

    def pred_segment(dl):
        ys=[];Ps=[];model.eval()
        with torch.inference_mode():
            for x,y,_ in dl:Ps.append(torch.softmax(model(x.to(device)),1).cpu().numpy());ys.extend(y.numpy().tolist())
        return np.asarray(ys,int),np.concatenate(Ps)

    hist=[];best=-1.;best_b=-1.;start=1;state=a.out/'resume_state.pt'
    if a.resume and state.exists():
        st=torch.load(state,map_location=device,weights_only=False);model.load_state_dict(st['model']);opt.load_state_dict(st['opt']);sched.load_state_dict(st['sched'])
        hist=st['hist'];best=st['best'];best_b=st['best_b'];start=st['epoch']+1
        random.setstate(st['py_rng']);np.random.set_state(st['np_rng']);torch.set_rng_state(st['torch_rng'].cpu())
        if torch.cuda.is_available() and st.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(st['cuda_rng'])
        print('RESUME seed',a.seed,'epoch',start,flush=True)

    for ep in range(start,a.epochs+1):
        model.train();ls=0.;seen=0
        for x,y,_ in trdl:
            opt.zero_grad(set_to_none=True);z=model(x.to(device));loss=F.cross_entropy(z,y.to(device));loss.backward();opt.step();ls+=float(loss.item())*len(y);seen+=len(y)
        sched.step();v=pred_subject(vadl);vm=metric_dict(v.y_true,v[['p_hc','p_ftd','p_ad']].to_numpy())
        hist.append({'seed':a.seed,'epoch':ep,'train_loss':ls/max(seen,1),'val_subject_macro_f1':vm['macro_f1'],'val_subject_bacc':vm['balanced_accuracy'],'val_subject_accuracy':vm['accuracy'],'lr':opt.param_groups[0]['lr']})
        improved=vm['macro_f1']>best+1e-12 or(abs(vm['macro_f1']-best)<=1e-12 and vm['balanced_accuracy']>best_b+1e-12)
        if improved:
            best=vm['macro_f1'];best_b=vm['balanced_accuracy'];torch.save({'model':model.state_dict(),'epoch':ep,'val_subject':vm},a.out/'best_subject_val.pt')
        torch.save({'model':model.state_dict(),'epoch':ep},a.out/'last.pt')
        torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'sched':sched.state_dict(),'hist':hist,'best':best,'best_b':best_b,'epoch':ep,
                    'py_rng':random.getstate(),'np_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},state)
        pd.DataFrame(hist).to_csv(a.out/'training_history.csv',index=False)
        print(f'seed={a.seed} epoch={ep:02d} valF1={vm["macro_f1"]:.4f} valBAcc={vm["balanced_accuracy"]:.4f}',flush=True)

    reports={}
    for rule,fn in [('last','last.pt'),('best_subject_val','best_subject_val.pt')]:
        st=torch.load(a.out/fn,map_location=device,weights_only=False);model.load_state_dict(st['model']);q=pred_subject(tedl);q['seed']=a.seed;q['checkpoint_rule']=rule
        q.to_csv(a.out/f'test_subject_predictions_{rule}.csv',index=False);yseg,Pseg=pred_segment(tedl)
        reports[rule]={'checkpoint_epoch':int(st['epoch']),'mean':metric_dict(q.y_true,q[['p_hc','p_ftd','p_ad']].to_numpy()),
                       'majority':metric_dict(q.y_true,q[['vote_hc','vote_ftd','vote_ad']].to_numpy()),'segment':metric_dict(yseg,Pseg)}
    report={'status':'COMPLETE_ADFTD_THREECLASS_SEALED_TEST','seed':a.seed,'epochs':a.epochs,'train_subjects':51,'val_subjects':18,'test_subjects':19,
            'train_windows':len(tr),'val_windows':len(va),'test_windows':len(te),'n_params':n_params,'complexity':analytical_complexity(),
            'test_seen_during_training':False,'augmentation':{'time_reverse_p':.5,'electrode_shuffle_p':.5,'time_mask_p':.5,'time_mask_fraction':.2},
            'reports':reports}
    (a.out/'seed_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    state.unlink(missing_ok=True);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
