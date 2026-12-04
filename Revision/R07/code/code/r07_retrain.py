"""Actual retraining with top-k channel ablation, or participant-label randomization.
This does NOT reuse a test-selected channel rank. Only validation-derived ranks
can guide top-k removal; randomized controls use a seeded channel subset.
"""
from r07_common import *

def retrain(cfg,row,mode,output,epochs=None):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset,DataLoader
    out=Path(output);out.mkdir(parents=True,exist_ok=True);logf=out/'progress.log'
    if (out/'DONE.json').exists():print('ALREADY DONE',out);return
    tr,va,te=partition(cfg,row)
    model,mu,sd,device,base,origep=model_and_norm(cfg,row)
    baseline_trained_model=model if mode=='label_random' else None
    from model import RNN_EEG
    ac=cfg['analysis'];epochs=int(epochs or ac['ablation_epochs'])
    if mode in ['top3','top5']:
        rankf=Path(cfg['out_root'])/'03_VALIDATION_RANK'/row['condition']/f"rep{row['repeat']:02d}_fold{row['fold']}_seed{row['seed']}"/'ranking.json'
        if not rankf.is_file():raise FileNotFoundError(f'Validation-only channel ranking required first: {rankf}')
        r=json.loads(rankf.read_text())
        if r.get('ranking_source')!='validation participants only' or not r.get('not_selected_using_test'):
            raise RuntimeError('Unsafe ranking provenance')
        k=int(mode[-1]);removed=r['ranked_channels_zero_based'][:k]
    elif mode=='random3':
        removed=np.random.default_rng(hashseed('random_retrain',*row.values())).choice(19,3,replace=False).tolist()
    elif mode=='label_random':
        removed=[]
    else:raise ValueError(mode)
    # All training patients are preloaded once. Train-only standardization is inherited
    # from exactly the corresponding R06 run for a matched intervention.
    manifest=subject_info(cfg,row['condition']).set_index('subject_id')
    data={sid:load_bag(cfg,row['condition'],sid) for sid in sorted(set(tr)|set(va)|set(te))}
    labelmap={sid:int(manifest.loc[sid,'label']) for sid in data}
    if mode=='label_random':
        rng=np.random.default_rng(hashseed('label_random',row['condition'],row['repeat'],row['fold'],row['seed']))
        y=np.asarray([labelmap[sid] for sid in tr]);rng.shuffle(y)
        labelmap.update({sid:int(v) for sid,v in zip(tr,y)})
    seed=int(row['seed']);torch.manual_seed(seed);np.random.seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=float(ac['ablation_lr']),weight_decay=float(ac['ablation_weight_decay']))
    sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=float(ac['ablation_gamma']))
    st=out/'resume_state.pt';bestfile=out/'best.pt';start=1;best=-1.;bestepoch=0
    rng=np.random.default_rng(hashseed('train_draws',row['condition'],row['repeat'],row['fold'],seed,mode))
    if st.is_file():
        c=torch.load(st,map_location='cpu',weights_only=True)
        model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);sched.load_state_dict(c['scheduler'])
        rng.bit_generator.state=c['rng_state'];start=int(c['epoch'])+1;best=float(c['best']);bestepoch=int(c['bestepoch'])
        log(logf,f'RESUME after epoch {start-1}')
    log(logf,f'START mode={mode} condition={row["condition"]} rep={row["repeat"]} fold={row["fold"]} seed={seed} removed_channels={removed} epoch {start}/{epochs}')
    batch=int(ac['ablation_batch']);wins=int(ac['ablation_windows_per_participant'])
    def normalized_with_mask(x):
        y=norm_raw(x,mu,sd)
        if removed:y[:,removed,:]=0
        return y
    def val_accuracy():
        model.eval();ys=[];ps=[]
        for sid in va:
            x=normalized_with_mask(data[sid]);p=score_prob(model,x,device,batch)
            ys.append(int(manifest.loc[sid,'label']));ps.append(float(p.mean()))
        from sklearn.metrics import balanced_accuracy_score
        return float(balanced_accuracy_score(ys,np.asarray(ps)>=.5))
    for ep in range(start,epochs+1):
        draws=[]
        for sid in tr:
            ix=rng.choice(len(data[sid]),wins,replace=len(data[sid])<wins)
            draws.extend((sid,int(x)) for x in ix)
        rng.shuffle(draws);model.train();total=0.;n=0
        for i in range(0,len(draws),batch):
            block=draws[i:i+batch]
            if len(block)<2:continue
            X=normalized_with_mask(np.stack([data[s][ix] for s,ix in block]))
            Y=np.asarray([labelmap[s] for s,ix in block],np.int64)
            xx=torch.as_tensor(X,device=device);yy=torch.as_tensor(Y,device=device)
            opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(xx),yy);loss.backward();opt.step()
            total+=float(loss.item());n+=1
        sched.step()
        # For label randomization, do NOT select against real validation labels.
        score=val_accuracy() if mode!='label_random' else float('nan')
        improve=(mode=='label_random') or (score>best+1e-12)
        if improve:
            if mode!='label_random':best=score
            bestepoch=ep
            torch.save({'state':model.state_dict(),'epoch':ep,'mode':mode,'removed_channels':removed},bestfile)
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'rng_state':rng.bit_generator.state,'epoch':ep,'best':best,'bestepoch':bestepoch},st)
        log(logf,f'epoch {ep}/{epochs} training_loss={total/max(n,1):.5f} val_BAcc={score} best_epoch={bestepoch}')
        update_progress(out/'PROGRESS.json',stage='training',status='RUNNING',epoch=ep,epochs=epochs,best_epoch=bestepoch,mode=mode,train_loss=total/max(n,1))
    model.load_state_dict(torch.load(bestfile,map_location='cpu',weights_only=True)['state']);model.eval()
    rows=[]
    for sid in te:
        x=normalized_with_mask(data[sid]);p=float(score_prob(model,x,device,batch).mean())
        rows.append({'subject_id':sid,'label':int(manifest.loc[sid,'label']),'mean_probability':p})
    test=pd.DataFrame(rows);test.to_csv(out/'test_subject_predictions.csv',index=False)
    if mode=='label_random':
        # Example attribution comparison on held-out participants. Not a performance claim.
        x,_=fixed_windows(cfg,row['condition'],te[0],0,int(ac['windows_per_draw']))
        x=norm_raw(x,mu,sd);rg=score_integrated_gradients(model,x*sd[None,:,None]+mu[None,:,None],mu,sd,device,steps=int(ac['ig_steps']))
        rg_true=score_integrated_gradients(baseline_trained_model,x*sd[None,:,None]+mu[None,:,None],mu,sd,device,steps=int(ac['ig_steps']))
        write_json(out/'sanity_attribution.json',{'test_participant':te[0],'integrated_gradients_scores':rg.tolist(),'trained_model_IG_scores':rg_true.tolist(),'spearman':spearman_scores(rg,rg_true),'top3_overlap':overlap(rg,rg_true),'randomization':'training participant labels permuted; no real-label validation selection'})
    else:
        from sklearn.metrics import balanced_accuracy_score,accuracy_score,roc_auc_score
        y=test.label.to_numpy(int);pp=test.mean_probability.to_numpy(float)
        write_json(out/'test_metrics.json',{'n':len(y),'accuracy':float(accuracy_score(y,pp>=.5)),'balanced_accuracy':float(balanced_accuracy_score(y,pp>=.5)), 'auroc':float(roc_auc_score(y,pp)) if len(np.unique(y))==2 else None})
    write_json(out/'DONE.json',{'status':'COMPLETE','condition':row['condition'],'repeat':row['repeat'],'fold':row['fold'],'seed':row['seed'],'mode':mode,'removed_channels_zero_based':removed,'selected_using_test':False,'best_epoch':bestepoch,'n_test':len(te)})
    st.unlink(missing_ok=True);update_progress(out/'PROGRESS.json',status='COMPLETE',stage='complete');log(logf,'RETRAIN COMPLETE')
