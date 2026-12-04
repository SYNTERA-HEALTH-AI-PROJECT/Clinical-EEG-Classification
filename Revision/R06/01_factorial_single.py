import argparse, json, sys, time, random
from pathlib import Path
import numpy as np, pandas as pd
import torch
import torch.nn.functional as F
from r06_common import *

def predict_role(model,cfg,condition,ids,mu,sd,q,device,batch,rd,role,policy,save_windows=True):
    rows=[]
    model.eval()
    for ii,sid in enumerate(ids,1):
        x,starts,index,label=load_subject_policy(cfg,condition,sid,policy,q)
        ps=[]
        with torch.inference_mode():
            for j in range(0,len(x),batch):
                xx=torch.from_numpy(normalize(x[j:j+batch],mu,sd)).to(device)
                ps.append(torch.softmax(model(xx),1)[:,1].cpu().numpy())
        p=np.concatenate(ps)
        if save_windows:
            save_window_prediction(cache_npz_path(rd,role,policy,sid),p,index,starts,label)
        rows.append(dict(subject_id=sid,label=label,n_windows=len(p),
                         mean_probability=float(p.mean()),
                         majority_probability=float((p>=.5).mean())))
    d=pd.DataFrame(rows)
    d.to_csv(Path(rd)/f"{role}_{policy}_subject_predictions.csv",index=False)
    return d

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--condition",required=True,choices=CONDITIONS)
    ap.add_argument("--repeat",type=int,choices=range(1,11),required=True)
    ap.add_argument("--fold",type=int,choices=range(1,6),required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--train-policy",required=True,choices=POLICIES)
    a=ap.parse_args();cfg=load_config(a.config)
    if a.seed not in cfg["model_seeds"]:raise ValueError(a.seed)

    rd=run_dir(cfg,a.condition,a.repeat,a.fold,a.seed,a.train_policy)
    rd.mkdir(parents=True,exist_ok=True)
    if (rd/"DONE.json").is_file():
        print("ALREADY COMPLETE",rd);return

    log=rd/"progress.log";prog=rd/"PROGRESS.json"
    q=load_qc(cfg,a.condition)
    trids,vaids,teids=split_ids(cfg,a.condition,a.repeat,a.fold,1,True)
    labels=dict(zip(subject_manifest(cfg,a.condition).subject_id.astype(str),
                    subject_manifest(cfg,a.condition).label.astype(int)))

    seed=a.seed
    seed_all(seed,torch)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0,str(model_file(cfg).parent))
    from model import RNN_EEG

    epochs=int(cfg["epochs"]);nper=int(cfg["windows_per_subject"])
    batch=int(cfg["batch_size"]);pbatch=int(cfg["predict_batch_size"])
    log_every=max(1,int(cfg.get("log_every_batches",10)))

    logmsg(log,f"RUN START condition={a.condition} repeat={a.repeat} fold={a.fold} seed={seed} train_policy={a.train_policy} device={device}")
    logmsg(log,f"participants train={len(trids)} val={len(vaids)} test={len(teids)}")
    heartbeat(prog,status="RUNNING",stage="normalization",condition=a.condition,repeat=a.repeat,
              fold=a.fold,seed=seed,train_policy=a.train_policy,epoch=0,epochs=epochs,device=str(device))

    mu,sd=train_stats(cfg,a.condition,trids,a.train_policy,q,seed)
    np.savez(rd/"train_norm.npz",mean=mu,std=sd)

    model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=float(cfg["learning_rate"]),weight_decay=float(cfg["weight_decay"]))
    sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=float(cfg["scheduler_gamma"]))
    rng=np.random.default_rng(seed)

    statep=rd/"resume_state.pt";bestp=rd/"best.pt"
    best=-1.;best_epoch=0;hist=[];start=1
    if statep.is_file():
        st=torch.load(statep,map_location=device,weights_only=False)
        model.load_state_dict(st["model"]);opt.load_state_dict(st["opt"]);sched.load_state_dict(st["sched"])
        best=float(st["best"]);best_epoch=int(st["best_epoch"]);hist=st["hist"];start=int(st["epoch"])+1
        rng.bit_generator.state=st["np_rng"]
        random.setstate(st["py_rng"]);torch.set_rng_state(st["torch_rng"].cpu())
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:torch.cuda.set_rng_state_all(st["cuda_rng"])
        logmsg(log,f"RESUME DETECTED next_epoch={start}")

    for ep in range(start,epochs+1):
        t0=time.time();model.train();draws=[]
        logmsg(log,f"EPOCH {ep:02d}/{epochs} START")
        heartbeat(prog,status="RUNNING",stage="sampling",epoch=ep,epochs=epochs)

        for sid in trids:
            x,_,_,_=load_subject_policy(cfg,a.condition,sid,a.train_policy,q)
            ix=rng.choice(len(x),size=nper,replace=len(x)<nper)
            draws.extend((sid,int(k)) for k in ix)
        rng.shuffle(draws)

        loss_sum=0.;nb=0
        for pos in range(0,len(draws),batch):
            chunk=draws[pos:pos+batch]
            if len(chunk)<2:continue
            xs=[];ys=[];cache={}
            for sid,ix in chunk:
                if sid not in cache:
                    cache[sid]=load_subject_policy(cfg,a.condition,sid,a.train_policy,q)[0]
                xs.append(cache[sid][ix]);ys.append(labels[sid])
            xx=torch.from_numpy(normalize(np.stack(xs),mu,sd)).to(device)
            yy=torch.tensor(ys,dtype=torch.long,device=device)
            opt.zero_grad(set_to_none=True);z=model(xx);loss=F.cross_entropy(z,yy);loss.backward();opt.step()
            loss_sum+=float(loss.item());nb+=1
            if nb%log_every==0:
                heartbeat(prog,status="RUNNING",stage="training",epoch=ep,epochs=epochs,
                          batch=nb,batches=math.ceil(len(draws)/batch),avg_loss=loss_sum/nb)
                print(f"epoch {ep:02d}/{epochs} batch {nb}/{math.ceil(len(draws)/batch)} avg_loss={loss_sum/nb:.4f}",flush=True)
        sched.step()

        heartbeat(prog,status="RUNNING",stage="validation",epoch=ep,epochs=epochs)
        val=predict_role(model,cfg,a.condition,vaids,mu,sd,q,device,pbatch,rd,"val_select",a.train_policy,False)
        vm=binary_metrics(val.label,val.mean_probability)
        score=vm["balanced_accuracy"]
        improved=score>best+1e-12
        if improved:
            best=score;best_epoch=ep
            torch.save({"state":model.state_dict(),"epoch":ep,"model_sha256":sha256(model_file(cfg))},bestp)
            logmsg(log,f"NEW BEST epoch={ep} val_BAcc={score:.4f}")
        hist.append(dict(epoch=ep,train_loss=loss_sum/max(nb,1),val_balanced_accuracy=score,
                         val_accuracy=vm["accuracy"],val_auroc=vm["auroc"],lr=opt.param_groups[0]["lr"]))
        pd.DataFrame(hist).to_csv(rd/"training_history.csv",index=False)
        torch.save({
            "model":model.state_dict(),"opt":opt.state_dict(),"sched":sched.state_dict(),
            "best":best,"best_epoch":best_epoch,"hist":hist,"epoch":ep,
            "np_rng":rng.bit_generator.state,"py_rng":random.getstate(),
            "torch_rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        },statep)
        logmsg(log,f"EPOCH {ep:02d}/{epochs} COMPLETE val_BAcc={score:.4f} best={best:.4f} elapsed_min={(time.time()-t0)/60:.1f}")

    ck=torch.load(bestp,map_location=device,weights_only=False);model.load_state_dict(ck["state"])
    results={}
    for role,ids in [("val",vaids),("test",teids)]:
        for policy in POLICIES:
            heartbeat(prog,status="RUNNING",stage=f"{role}_{policy}_inference",epoch=epochs,epochs=epochs)
            d=predict_role(model,cfg,a.condition,ids,mu,sd,q,device,pbatch,rd,role,policy,True)
            results[f"{role}_{policy}"]=binary_metrics(d.label,d.mean_probability)
            logmsg(log,f"{role.upper()} {policy} BAcc={results[f'{role}_{policy}']['balanced_accuracy']:.4f} AUROC={results[f'{role}_{policy}']['auroc']}")

    atomic_json(rd/"metrics.json",{
        "status":"COMPLETE","condition":a.condition,"repeat":a.repeat,"fold":a.fold,
        "seed":seed,"train_policy":a.train_policy,"best_epoch":best_epoch,
        "train_participants":len(trids),"val_participants":len(vaids),"test_participants":len(teids),
        "test_used_for_selection":False,"metrics":results,
        "official_model_sha256":sha256(model_file(cfg))
    })
    atomic_json(rd/"DONE.json",{"status":"COMPLETE"})
    statep.unlink(missing_ok=True)
    heartbeat(prog,status="COMPLETE",stage="saved",best_epoch=best_epoch)
    logmsg(log,"RUN COMPLETE")
    cleanup(torch)

if __name__=="__main__":main()
