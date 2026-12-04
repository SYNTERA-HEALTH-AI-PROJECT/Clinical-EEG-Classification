"""Guard-boundary sensitivity run of ASEEG EC adaptation of official MTDNet RNN_EEG.
Not a reproduction of the paper's original-dataset experiments.
Subject-disjoint existing folds, frozen Phase4A strict QC, train-only normalization, subject-balanced crop sampling.
Sensitivity retraining (NOT the original all-windows pilot; NOT original-dataset reproduction).
"""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss


def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def metrics(df,col):
    y=df.label.to_numpy(int); p=df[col].to_numpy(float); z=(p>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
    return {'n':len(y),'accuracy':float(accuracy_score(y,z)), 'balanced_accuracy':float(balanced_accuracy_score(y,z)),
            'macro_f1':float(f1_score(y,z,average='macro',zero_division=0)),
            'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,
            'brier':float(brier_score_loss(y,p)), 'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}


# QC mask is indexed by ORIGINAL NPZ index, never by a newly compacted bag.
QC_MASKS = {}

def load_subject(root,sid):
    path=root/'subjects'/f'{sid}.npz'
    with np.load(path,allow_pickle=False) as z:
        x=z['X'].astype(np.float32)
        original_keep=z['retained'].astype(bool)
        starts=z['starts'].astype(np.int64)
        stored_label=int(z['label'])
        sfreq=float(z['sfreq'])
    if x.ndim!=3 or x.shape[1:]!=(19,128) or len(x)!=len(original_keep) or len(x)!=len(starts):
        raise ValueError(f'Invalid bag shape {sid}: {x.shape}')
    if sfreq!=128 or stored_label!=int(sid.startswith('sz')):
        raise ValueError(f'Invalid sampling/label {sid}')
    if sid not in QC_MASKS:raise ValueError(f'Missing frozen mask for {sid}')
    expected_starts, qc_keep=QC_MASKS[sid]
    if len(starts)!=len(expected_starts) or not np.array_equal(starts,expected_starts):
        raise ValueError(f'QC-to-NPZ alignment failure: {sid}')
    if not original_keep.all():raise ValueError(f'Expected original all-windows NPZ: {sid}')
    x=x[qc_keep]
    if len(x)==0 or not np.isfinite(x).all():raise ValueError(f'Empty/non-finite QC bag: {sid}')
    return x

def load_frozen_qc(root, qc_path, manifest, folds):
    q=pd.read_csv(qc_path)
    required={'subject_id','npz_index','start_sample','fold','label','qc_status','retained_qc'}
    if not required.issubset(q.columns):raise ValueError(f'Missing QC columns: {required-set(q.columns)}')
    if len(q)!=60417 or q.duplicated(['subject_id','npz_index']).any():
        raise ValueError('QC manifest must contain 60,417 unique original NPZ indices')
    allowed={'KEEP_AUDITED','REJECT_PHASE1','UNASSESSED','REJECT_GUARD'}
    if set(q.qc_status)-allowed:raise ValueError('Unexpected QC status')
    expected=q.qc_status.eq('KEEP_AUDITED').astype(int)
    if not q.retained_qc.astype(int).eq(expected).all():raise ValueError('Inconsistent QC keep flags')
    # Verify the QC file against the original immutable Phase2 manifest; names, counts, starts, labels, folds.
    orig=pd.read_csv(root/'segment_manifest.csv')
    key=['subject_id','npz_index']
    merged=q.merge(orig,on=key,how='outer',validate='one_to_one',indicator=True,suffixes=('_qc','_orig'))
    if len(merged)!=len(q) or not merged._merge.eq('both').all():raise ValueError('QC and original segment identity mismatch')
    for c in ('start_sample','fold','label'):
        if not merged[c+'_qc'].eq(merged[c+'_orig']).all():raise ValueError(f'QC mismatch for {c}')
    if not orig.retained.astype(int).eq(1).all():raise ValueError('Original Phase2 manifest is not all-windows')
    if set(q.subject_id)!=set(manifest.subject_id):raise ValueError('QC subject set mismatch')
    if q.qc_status.value_counts().get('REJECT_PHASE1',0)!=5655 or q.qc_status.value_counts().get('UNASSESSED',0)!=8:
        raise ValueError('Original rejected and unassessed windows were modified')
    if not (0 < q.retained_qc.sum() < 54754) or q.qc_status.value_counts().get('REJECT_GUARD',0)==0:
        raise ValueError('Expected stricter guard mask; do not reuse Phase4A exact mask')
    test=folds[folds.role=='test'].set_index('subject_id').outer_fold
    QC_MASKS.clear()
    for sid,g in q.groupby('subject_id'):
        g=g.sort_values('npz_index')
        idx=g.npz_index.to_numpy(int)
        if not np.array_equal(idx,np.arange(len(idx))):raise ValueError(f'Non-contiguous NPZ indices: {sid}')
        if not g.fold.eq(int(test.loc[sid])).all():raise ValueError(f'Fold mismatch: {sid}')
        if not g.label.eq(int(sid.startswith('sz'))).all():raise ValueError(f'Label mismatch: {sid}')
        if not g.retained_qc.any():raise ValueError(f'No retained windows: {sid}')
        QC_MASKS[sid]=(g.start_sample.to_numpy(np.int64),g.retained_qc.to_numpy(bool))
    return q


def train_stats(root, ids, seed):
    rng=np.random.default_rng(seed); sums=np.zeros(19,np.float64); ss=np.zeros(19,np.float64); n=0
    for sid in ids:
        x=load_subject(root,sid)
        x=x[rng.choice(len(x),min(len(x),200),replace=False)].astype(np.float64)
        sums+=x.sum((0,2));ss+=np.square(x).sum((0,2));n+=len(x)*128
    mu=sums/n; sd=np.maximum(np.sqrt(np.maximum(ss/n-mu**2,1e-12)),1e-6)
    return mu.astype('float32'),sd.astype('float32')


def normalize(x, mu, sd):
    return np.clip((x-mu[None,:,None])/sd[None,:,None],-12,12).astype('float32')


def predict_subject(model,root,sid,mu,sd,device,batch):
    x=load_subject(root,sid); ps=[]
    model.eval()
    with torch.inference_mode():
        for i in range(0,len(x),batch):
            xx=torch.from_numpy(normalize(x[i:i+batch],mu,sd)).to(device)
            ps.append(model(xx).softmax(1)[:,1].cpu().numpy())
    p=np.concatenate(ps)
    return {'subject_id':sid,'n_windows':len(p),'mean_probability':float(p.mean()),'majority_probability':float((p>=.5).mean())}


def evaluate(model,root,part,mu,sd,device,batch):
    out=[]
    for r in part.itertuples():
        d=predict_subject(model,root,r.subject_id,mu,sd,device,batch)
        d['label']=int(r.label);out.append(d)
    return pd.DataFrame(out)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--root',required=True);a.add_argument('--folds',required=True);a.add_argument('--repo',required=True);a.add_argument('--out',required=True);a.add_argument('--qc-manifest',required=True)
    a.add_argument('--epochs',type=int,default=30);a.add_argument('--windows-per-subject',type=int,default=64)
    a.add_argument('--batch',type=int,default=128);a.add_argument('--lr',type=float,default=5e-4);a.add_argument('--seed',type=int,default=2026)
    a.add_argument('--fold',type=int,choices=[1,2,3,4,5],default=None)
    args=a.parse_args();root=Path(args.root); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    repo=Path(args.repo).resolve(); model_file=repo/'src'/'model.py'
    if not model_file.exists():raise FileNotFoundError(f'Official src/model.py missing: {model_file}')
    sys.path.insert(0,str(model_file.parent));from model import RNN_EEG
    manifest=pd.read_csv(root/'subject_manifest.csv'); folds=pd.read_csv(args.folds)
    if not {'subject_id','label','n_retained'}.issubset(manifest):raise ValueError('Bad manifest columns')
    if not {'outer_fold','role','subject_id','diagnosis'}.issubset(folds):raise ValueError('Bad folds columns')
    if manifest.subject_id.duplicated().any() or len(manifest)!=101 or manifest.label.value_counts().to_dict()!={0:50,1:51}:
        raise ValueError('Expected 101 distinct EC subjects (50 HC, 51 SZ)')
    if set(manifest.subject_id)!=set(folds.subject_id):raise ValueError('Fold and manifest subject sets disagree')
    if folds.duplicated(['outer_fold','subject_id']).any() or sorted(folds.outer_fold.unique().tolist())!=[1,2,3,4,5]:raise ValueError('Invalid folds')
    if (folds.groupby('outer_fold').subject_id.nunique()!=101).any():raise ValueError('Each fold must assign all 101 people')
    if (folds.groupby('subject_id').role.apply(lambda s:(s=='test').sum())!=1).any():raise ValueError('Subjects must appear in test once')
    if set(folds.role)!={'train','val','test'}:raise ValueError('Missing role')
    labels=dict(zip(manifest.subject_id,manifest.label))
    if any(labels[r.subject_id]!=int(r.diagnosis=='SZ') for r in folds.itertuples()):raise ValueError('Diagnosis mapping mismatch')
    if (manifest.n_retained<=0).any():raise ValueError('Zero-retention bags')
    q=load_frozen_qc(root,args.qc_manifest,manifest,folds)
    # Preflight: verify exact NPZ starts, labels, dimensions and availability before training.
    for sid in manifest.subject_id: load_subject(root,sid)
    print(f'Guard QC preflight passed: 101 subjects; {int(q.retained_qc.sum())} windows',flush=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'; print('DEVICE',device,flush=True)
    provenance={'model':'Official unmodified RNN_EEG, adapted to ASEEG EC; not original-dataset reproduction',
                'official_model_sha256':sha256(model_file),'folds_sha256':sha256(args.folds),
                'manifest_sha256':sha256(root/'subject_manifest.csv'),'qc_manifest_sha256':sha256(args.qc_manifest),'config':vars(args),
                'normalization':'train-subject channel mean/std estimated from <=200 windows per train subject; clip [-12,12]',
                'window_policy':'FROZEN guard mask: subset of Phase4A strict; excludes adjacent windows; no rejected/unassessed windows added; train-only normalization; full retained val/test',
                'n_qc_retained':int(q.retained_qc.sum()),'n_qc_excluded':int((~q.retained_qc.astype(bool)).sum()),
                'checkpoint':'validation subject-level balanced accuracy only; never test-based selection'}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    oof=[];all_hist=[]
    for fold in ([args.fold] if args.fold else range(1,6)):
        seed=args.seed+fold;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        ff=folds[folds.outer_fold==fold];parts={}
        for role in ('train','val','test'):
            ids=ff.loc[ff.role==role,'subject_id'].tolist()
            parts[role]=manifest.set_index('subject_id').loc[ids].reset_index()
            if not ids:raise ValueError(f'Fold {fold}: empty {role}')
        sets={r:set(p.subject_id) for r,p in parts.items()}
        if any(sets[x]&sets[y] for x,y in [('train','val'),('train','test'),('val','test')]):raise ValueError('LEAKAGE')
        mu,sd=train_stats(root,parts['train'].subject_id,seed)
        np.savez(out/f'fold{fold}_train_norm.npz',mean=mu,std=sd,train_subjects=np.asarray(parts['train'].subject_id,dtype='U32'))
        model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
        with torch.inference_mode():
            check=model(torch.zeros(2,19,128,device=device))
        if tuple(check.shape)!=(2,2):raise RuntimeError(f'Unexpected model shape: {check.shape}')
        params=sum(p.numel() for p in model.parameters());print(f'Fold {fold}: {params} official architecture parameters',flush=True)
        opt=torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=1e-8)
        sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.98)
        rng=np.random.default_rng(seed);best=-1.;best_epoch=0
        for epoch in range(1,args.epochs+1):
            model.train(); draws=[]
            for sid in parts['train'].subject_id:
                x=load_subject(root,sid); idx=rng.choice(len(x),size=args.windows_per_subject,replace=len(x)<args.windows_per_subject)
                for ix in idx:draws.append((sid,int(ix)))
            rng.shuffle(draws);loss_sum=0.;n_batches=0
            # Crop training as in official script; subject-balanced samples via equal per-subject draws.
            for pos in range(0,len(draws),args.batch):
                chunk=draws[pos:pos+args.batch]
                xs=[];ys=[];cache={}
                for sid,ix in chunk:
                    if sid not in cache:cache[sid]=load_subject(root,sid)
                    xs.append(cache[sid][ix]);ys.append(labels[sid])
                if len(xs)<2:continue # BatchNorm needs >=2
                xx=torch.from_numpy(normalize(np.stack(xs),mu,sd)).to(device)
                yy=torch.tensor(ys,dtype=torch.long,device=device)
                opt.zero_grad(set_to_none=True);logits=model(xx);loss=torch.nn.functional.cross_entropy(logits,yy)
                loss.backward();opt.step();loss_sum+=float(loss.item());n_batches+=1
            sched.step()
            val=evaluate(model,root,parts['val'],mu,sd,device,args.batch)
            score=metrics(val,'mean_probability')['balanced_accuracy']
            all_hist.append({'fold':fold,'epoch':epoch,'loss':loss_sum/max(n_batches,1),'val_subject_bac':score})
            if score>best+1e-12:
                best=score;best_epoch=epoch
                torch.save({'state':model.state_dict(),'fold':fold,'epoch':epoch,'official_model_sha256':sha256(model_file)},out/f'fold{fold}_best.pt')
            print(f'fold={fold} epoch={epoch} val_BAC={score:.4f} best={best:.4f}',flush=True)
        # Test accessed only after checkpoint has been selected on validation.
        ck=torch.load(out/f'fold{fold}_best.pt',map_location=device,weights_only=False)
        model.load_state_dict(ck['state']);test=evaluate(model,root,parts['test'],mu,sd,device,args.batch)
        test['fold']=fold;test['best_epoch']=best_epoch;test.to_csv(out/f'fold{fold}_test_subjects.csv',index=False)
        oof.append(test)
        print('fold',fold,'test subjects',len(test),'best epoch',best_epoch,flush=True)
        pd.DataFrame(all_hist).to_csv(out/'validation_history.csv',index=False)
    pred=pd.concat(oof,ignore_index=True)
    if args.fold is None and (len(pred)!=101 or pred.subject_id.duplicated().any()):raise ValueError('OOF coverage failure')
    pred.to_csv(out/'OOF_subject_predictions.csv',index=False)
    if args.fold is None:
        exp=q.groupby('subject_id').retained_qc.sum()
        if not pred.set_index('subject_id').n_windows.sort_index().eq(exp.sort_index()).all():
            raise ValueError('Test predictions did not use ALL and ONLY strict QC windows')
    result={c:metrics(pred,c) for c in ['mean_probability','majority_probability']};result['official_architecture_adapted_not_paper_reproduction']=True
    (out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
