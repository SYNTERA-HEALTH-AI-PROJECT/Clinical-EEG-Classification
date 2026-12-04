"""Phase 7 EXPLORATORY: matched-seed attention vs true/shuffled quality controls.

Reuses exact Phase4B frozen checkpoint, train-only normalization, fixed five subject folds,
strict audited QC set. It does not recreate the published datasets or prove causality.

Every arm in a given (fold, repeat) shares an identical initial attention subnetwork,
initial bag logit, subject training order, learning rate, and validation selection.
The quality gate is zero-output at initialization; sham permutes Q *within subject*
without changing features, labels, split, QC membership, or quality distribution.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def stable_seed(*parts):
    digest = hashlib.sha256('|'.join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], 'big') % (2**32)


def npz_bag(root, sid, qc):
    with np.load(root / 'subjects' / f'{sid}.npz', allow_pickle=False) as a:
        x = a['X'].astype('float32')
        starts = a['starts'].astype('int64')
        if x.ndim != 3 or x.shape[1:] != (19, 128) or float(a['sfreq']) != 128:
            raise ValueError(f'Unexpected NPZ shape/rate for {sid}')
        if not np.asarray(a['retained']).astype(bool).all():
            raise ValueError('Expected original all-window NPZ')
        if int(a['label']) != int(sid.startswith('sz')):
            raise ValueError(f'Label mismatch: {sid}')
    q = qc[sid].sort_values('npz_index')
    if (len(q) != len(x) or not np.array_equal(q.npz_index.to_numpy(), np.arange(len(x)))
            or not np.array_equal(q.start_sample.to_numpy(), starts)):
        raise ValueError(f'QC index alignment failure: {sid}')
    keep = q.retained_qc.to_numpy(dtype=bool)
    if not keep.any() or not q.qc_status.eq('KEEP_AUDITED').equals(pd.Series(keep, index=q.index)):
        raise ValueError(f'Invalid strict mask: {sid}')
    return x[keep], starts[keep], np.flatnonzero(keep)


def quality_proxy(x):
    # The original Phase6 proxy calculation; generic descriptors only, not artifact labels.
    d = np.diff(x, axis=2)
    return np.stack([
        np.sqrt(np.mean(x*x, axis=(1,2))),
        np.mean(np.abs(d), axis=(1,2)),
        np.mean(np.abs(d) < .01, axis=(1,2)),
        np.mean(np.abs(x) > 8, axis=(1,2)),
        np.mean(np.max(x, axis=2) - np.min(x, axis=2), axis=1)
    ], axis=1).astype('float32')


def extract(model, root, sid, qc, mu, sd, device, batch):
    x, starts, original_indices = npz_bag(root, sid, qc)
    hidden, logits, qvals, hook_results = [], [], [], []
    def hook(_mod, _inp, output):
        hook_results.append(output.detach().cpu().numpy())
    handle = model.time_norm.register_forward_hook(hook)
    try:
        model.eval()
        with torch.inference_mode():
            for j in range(0, len(x), batch):
                xx = np.clip((x[j:j+batch]-mu[None,:,None])/sd[None,:,None], -12, 12).astype('float32')
                hook_results.clear()
                ll = model(torch.from_numpy(xx).to(device)).cpu().numpy()
                if len(hook_results) != 1 or len(hook_results[0]) != len(ll):
                    raise ValueError('Hook mismatch')
                hidden.append(hook_results[0])
                logits.append(ll)
                qvals.append(quality_proxy(xx))
    finally:
        handle.remove()
    return dict(H=np.concatenate(hidden), L=np.concatenate(logits), Q=np.concatenate(qvals),
                starts=starts, index=original_indices)


def score(y, p):
    y = np.asarray(y, int); p = np.asarray(p, float)
    pred = p >= .5
    return dict(n=int(len(y)), correct=int((pred == y).sum()),
                accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, average='macro', zero_division=0)),
                auroc=float(roc_auc_score(y,p)) if len(set(y)) == 2 else None)


class BagPool(nn.Module):
    def __init__(self, quality=False):
        super().__init__()
        self.quality = quality
        self.att = nn.Sequential(nn.Linear(17,16), nn.Tanh(), nn.Linear(16,1))
        if quality:
            self.qgate = nn.Sequential(nn.Linear(5,8), nn.Tanh(), nn.Linear(8,1))
            nn.init.zeros_(self.qgate[-1].weight)
            nn.init.zeros_(self.qgate[-1].bias)
        self.bias = nn.Parameter(torch.tensor(0.))
        self.log_temperature = nn.Parameter(torch.tensor(0.))

    def forward(self, z, q, margin):
        s = self.att(z).squeeze(-1)
        qterm = torch.zeros_like(s)
        if self.quality:
            qterm = self.qgate(q).squeeze(-1)
            s = s + qterm
        w = torch.softmax(s, dim=0)
        logit = (w * margin).sum() * torch.exp(self.log_temperature.clamp(-2, 2)) + self.bias
        return logit, w, qterm


def main():
    p = argparse.ArgumentParser()
    for key in ['root','folds','repo','strict-dir','qc-manifest','out']:
        p.add_argument('--'+key, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[2026,2027,2028])
    p.add_argument('--epochs', type=int, default=75)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--fold', type=int, choices=range(1,6))
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or not a.seeds or a.epochs < 1 or a.patience < 1:
        raise ValueError('Invalid seeds/epoch controls')
    root = Path(a.root)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    strict = Path(a.strict_dir)
    modelpath = Path(a.repo)/'src'/'model.py'
    provenance = json.loads((strict/'provenance.json').read_text())
    if (sha(modelpath) != provenance['official_model_sha256'] or
        sha(a.folds) != provenance['folds_sha256'] or
        sha(a.qc_manifest) != provenance['qc_manifest_sha256']):
        raise ValueError('Phase4B source/fold/QC SHA mismatch; aborting')
    q = pd.read_csv(a.qc_manifest)
    if (len(q) != 60417 or int(q.retained_qc.sum()) != 54754 or
        q.duplicated(['subject_id','npz_index']).any() or
        (q.retained_qc.astype(bool) != q.qc_status.eq('KEEP_AUDITED')).any()):
        raise ValueError('Strict QC mask changed')
    qc = {sid:g for sid,g in q.groupby('subject_id')}
    folds = pd.read_csv(a.folds)
    manifest = pd.read_csv(root/'subject_manifest.csv')
    if (len(manifest)!=101 or manifest.subject_id.duplicated().any() or
        set(qc) != set(manifest.subject_id) or
        folds.duplicated(['outer_fold','subject_id']).any() or
        (folds.groupby('subject_id').role.apply(lambda r: sum(r=='test')) != 1).any() or
        set(folds.role) != {'train','val','test'}):
        raise ValueError('Subject manifest/fold audit failed')
    baseline = pd.read_csv(strict/'OOF_subject_predictions.csv').set_index('subject_id')
    if len(baseline)!=101 or baseline.index.has_duplicates:
        raise ValueError('Strict baseline OOF absent')
    truth = dict(zip(manifest.subject_id, manifest.label.astype(int)))
    sys.path.insert(0,str(modelpath.parent))
    from model import RNN_EEG
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('DEVICE',device, 'SEEDS',a.seeds, flush=True)
    all_predictions, history, summaries, attention_summaries = [], [], [], []
    arms = ['attention_only','quality_true','quality_shuffled']

    for fold in ([a.fold] if a.fold else range(1,6)):
        ff = folds[folds.outer_fold==fold]
        groups = {r:ff[ff.role==r].subject_id.tolist() for r in ['train','val','test']}
        if (set.union(*(set(g) for g in groups.values())) != set(manifest.subject_id)
            or sum(map(len,groups.values())) != 101 or
            any(len(set(groups[r]).intersection(groups[t])) for r in groups for t in groups if r<t)):
            raise ValueError('Inconsistent group assignment')
        with np.load(strict/f'fold{fold}_train_norm.npz',allow_pickle=False) as n:
            mu=n['mean'].astype('float32'); sd=n['std'].astype('float32')
        if mu.shape!=(19,) or sd.shape!=(19,) or (sd<=0).any():
            raise ValueError('Invalid train-only normalization')
        model = RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
        checkpoint=torch.load(strict/f'fold{fold}_best.pt', map_location=device,weights_only=True)
        if checkpoint.get('official_model_sha256')!=sha(modelpath) or int(checkpoint['fold'])!=fold:
            raise ValueError('Checkpoint hash/fold mismatch')
        model.load_state_dict(checkpoint['state']);model.eval()
        for par in model.parameters(): par.requires_grad_(False)
        print('FOLD',fold,'extracting frozen features once',flush=True)
        feats = {sid:extract(model,root,sid,qc,mu,sd,device,a.batch)
                 for role in groups for sid in groups[role]}
        for sid in groups['test']:
            l=feats[sid]['L']
            reconstructed=torch.softmax(torch.from_numpy(l),dim=1)[:,1].numpy()
            if (len(l)!=int(baseline.loc[sid,'n_windows']) or
                abs(float(reconstructed.mean())-float(baseline.loc[sid,'mean_probability']))>2e-5):
                raise ValueError(f'Phase4B frozen inference mismatch: {sid}')
        trh=np.concatenate([feats[s]['H'] for s in groups['train']])
        trl=np.concatenate([feats[s]['L'] for s in groups['train']])
        ztr=np.column_stack([trh,trl[:,1]-trl[:,0]])
        qtr=np.concatenate([feats[s]['Q'] for s in groups['train']])
        zm=ztr.mean(0);zs=np.maximum(ztr.std(0),1e-5)
        qm=qtr.mean(0);qs=np.maximum(qtr.std(0),1e-5)
        np.savez(out/f'fold{fold}_train_only_scaler.npz',zm=zm,zs=zs,qm=qm,qs=qs)
        bags={}
        for sid,f in feats.items():
            margin=f['L'][:,1]-f['L'][:,0]
            zz=np.column_stack([f['H'],margin])
            bags[sid] = (
                torch.tensor(np.clip((zz-zm)/zs,-5,5),dtype=torch.float32,device=device),
                torch.tensor(np.clip((f['Q']-qm)/qs,-5,5),dtype=torch.float32,device=device),
                torch.tensor(margin,dtype=torch.float32,device=device))
        del model, feats
        posweight = sum(truth[s]==0 for s in groups['train']) / max(1,sum(truth[s]==1 for s in groups['train']))
        posweight_tensor = torch.tensor(posweight,device=device,dtype=torch.float32)

        for repeat_seed in a.seeds:
            seed=stable_seed('phase7',fold,repeat_seed)
            # All 3 heads share initial attention weights and same bag order.
            torch.manual_seed(seed)
            base_head=BagPool(False)
            base_params = {k:v.detach().cpu().clone() for k,v in base_head.state_dict().items()}
            for arm in arms:
                quality = arm!='attention_only'
                torch.manual_seed(seed)
                head=BagPool(quality).to(device)
                for key,tensor in base_params.items():
                    if not torch.equal(head.state_dict()[key].cpu(),tensor):
                        raise ValueError('Matched initial attention weights mismatch')
                shuffled = {}
                if arm=='quality_shuffled':
                    for sid,(_,qq,_) in bags.items():
                        rng=np.random.default_rng(stable_seed('Qsham',fold,repeat_seed,sid))
                        index = rng.permutation(len(qq))
                        shuffled[sid] = qq[torch.as_tensor(index,dtype=torch.long,device=device)]
                def bag_for(sid):
                    zz,qq,margin=bags[sid]
                    return zz, shuffled[sid] if arm=='quality_shuffled' else qq, margin
                # Zero-initialized quality gate gives identical predictions before training.
                if quality:
                    with torch.inference_mode():
                        for sid in groups['train'][:2]:
                            zz,qq,margin=bag_for(sid)
                            ref=base_head.to(device)(zz,qq,margin)[0]
                            got=head(zz,qq,margin)[0]
                            if not torch.allclose(ref,got,atol=1e-6,rtol=1e-6):
                                raise ValueError('Head initial predictions differ')
                opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-3)
                best=-1.; best_epoch=None; wait=0
                filename=out/f'fold{fold}_seed{repeat_seed}_{arm}_best.pt'
                def evaluate(ids, with_attention=False):
                    head.eval();rows=[];wrows=[]
                    with torch.inference_mode():
                        for sid in ids:
                            zz,qq,margin=bag_for(sid)
                            logit,weights,qterm=head(zz,qq,margin)
                            rows.append(dict(subject_id=sid,label=int(truth[sid]),
                                             probability=float(torch.sigmoid(logit).item()),n_windows=len(margin)))
                            if with_attention:
                                w=weights.detach().cpu().numpy()
                                wrows.append(dict(fold=fold,seed=repeat_seed,arm=arm,subject_id=sid,
                                    n_windows=len(w),sum_attention=float(w.sum()),
                                    effective_fraction=float(1/np.square(w).sum()/len(w)),
                                    max_attention=float(w.max()),
                                    qgate_std=float(qterm.std(unbiased=False).item())))
                    return pd.DataFrame(rows),wrows
                for epoch in range(1,a.epochs+1):
                    head.train()
                    ordered=list(groups['train'])
                    random.Random(stable_seed('order',fold,repeat_seed,epoch)).shuffle(ordered)
                    losses=[]
                    for sid in ordered:
                        zz,qq,margin=bag_for(sid)
                        opt.zero_grad(set_to_none=True)
                        logit,_,_=head(zz,qq,margin)
                        target=torch.tensor(float(truth[sid]),dtype=torch.float32,device=device)
                        loss=nn.functional.binary_cross_entropy_with_logits(logit,target,pos_weight=posweight_tensor)
                        if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
                        loss.backward(); nn.utils.clip_grad_norm_(head.parameters(),5.0); opt.step()
                        losses.append(loss.item())
                    val,_=evaluate(groups['val']);sc=score(val.label,val.probability)
                    bac=sc['balanced_accuracy']
                    history.append(dict(fold=fold,seed=repeat_seed,arm=arm,epoch=epoch,
                                        train_loss=float(np.mean(losses)),val_bac=bac,val_macro_f1=sc['macro_f1']))
                    if bac>best+1e-12:
                        best=bac;best_epoch=epoch;wait=0
                        torch.save(dict(state=head.state_dict(),fold=fold,seed=repeat_seed,arm=arm,
                                        best_epoch=epoch,validation_bac=best), filename)
                    else:
                        wait+=1
                    if wait>=a.patience: break
                ck=torch.load(filename,map_location=device,weights_only=True)
                head.load_state_dict(ck['state'])
                test,wstats=evaluate(groups['test'],with_attention=True)
                test['fold']=fold;test['seed']=repeat_seed;test['arm']=arm;test['best_epoch']=best_epoch
                all_predictions.append(test);attention_summaries.extend(wstats)
                fold_scores=score(test.label,test.probability)
                summaries.append(dict(fold=fold,seed=repeat_seed,arm=arm,best_epoch=best_epoch,
                                      val_bac=best,parameters=sum(x.numel() for x in head.parameters()),**fold_scores))
                print(' FOLD',fold,'SEED',repeat_seed,arm,'best_epoch',best_epoch,
                      'valBAC',round(best,4),'test_n',len(test),flush=True)
        del bags
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    preds=pd.concat(all_predictions,ignore_index=True)
    expected={('attention_only',seed) for seed in a.seeds} | {('quality_true',seed) for seed in a.seeds} | {('quality_shuffled',seed) for seed in a.seeds}
    if a.fold is None:
        if set(zip(preds.arm,preds.seed))!=expected:
            raise ValueError('Missing experimental arms')
        for (arm,seed),frame in preds.groupby(['arm','seed']):
            if len(frame)!=101 or frame.subject_id.duplicated().any() or frame.n_windows.sum()!=54754:
                raise ValueError('OOF coverage / strict window count failure')
    preds.to_csv(out/'phase7_OOF.csv',index=False)
    pd.DataFrame(history).to_csv(out/'phase7_validation_history.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'phase7_fold_metrics.csv',index=False)
    pd.DataFrame(attention_summaries).to_csv(out/'phase7_attention_summaries.csv',index=False)
    if a.fold is None:
        pooled=[];comparisons=[]
        for seed in a.seeds:
            arms_pred={arm:preds[(preds.seed==seed)&(preds.arm==arm)].set_index('subject_id').sort_index()
                       for arm in arms}
            for arm,g in arms_pred.items():
                pooled.append(dict(seed=seed,arm=arm,**score(g.label,g.probability)))
            for ref,new in [('attention_only','quality_true'),('quality_shuffled','quality_true'),('attention_only','quality_shuffled')]:
                aa,bb=arms_pred[ref],arms_pred[new]
                if (not aa.index.equals(bb.index) or not aa.label.equals(bb.label) or
                    not aa.n_windows.equals(bb.n_windows) or not aa.fold.equals(bb.fold)):
                    raise ValueError('Unmatched paired subjects')
                y=aa.label.to_numpy();preda=aa.probability.to_numpy()>=.5;predb=bb.probability.to_numpy()>=.5
                corrected=int(((preda!=y)&(predb==y)).sum());harmed=int(((preda==y)&(predb!=y)).sum())
                comparisons.append(dict(seed=seed,old=ref,new=new,corrected=corrected,harmed=harmed,
                                        delta_accuracy=float((predb==y).mean()-(preda==y).mean()),
                                        delta_bac=float(balanced_accuracy_score(y,predb)-balanced_accuracy_score(y,preda)),
                                        delta_auroc=float(roc_auc_score(y,bb.probability)-roc_auc_score(y,aa.probability))))
        pd.DataFrame(pooled).to_csv(out/'phase7_seed_metrics.csv',index=False)
        pd.DataFrame(comparisons).to_csv(out/'phase7_paired_by_seed.csv',index=False)
        print(pd.DataFrame(pooled).to_string(index=False),flush=True)
    (out/'phase7_provenance.json').write_text(json.dumps(dict(
        status='EXPLORATORY REPEATED-SEED / SHAM QUALITY CONTROL, NOT CONFIRMATORY',
        fixed_fold_sha256=sha(a.folds),fixed_qc_sha256=sha(a.qc_manifest),model_sha256=sha(modelpath),
        strict_phase4b= str(strict),seeds=a.seeds,folds=[a.fold] if a.fold else list(range(1,6)),
        retained_strict_windows=54754,uses_frozen_phase4b_encoder=True,
        matching='Same base head initialization and subject training order for each arm at the same fold/seed; zero output Q gate',
        sham='Quality feature rows independently permuted WITHIN each subject in train, val, test; original EEG features and labels unchanged',
        checkpoint_selection='subject-level validation balanced accuracy, never test',
        inference_warning='Repeated seeds share subjects; never treat seeds as independent patients. Prior development has already inspected held-out folds.',
        attention_warning='Pooling attention is not a clinical or causal EEG explanation.',
        quality_warning='Five generic waveform quality proxies are not validated artifact labels.'
    ),indent=2))
    print('Completed Phase7. Results in',out,flush=True)


if __name__=='__main__': main()
