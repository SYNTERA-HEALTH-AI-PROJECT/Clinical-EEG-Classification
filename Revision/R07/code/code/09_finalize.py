"""Participant-clustered XAI reliability reports; no new training.
Counts completed individual jobs. Never calls partial results COMPLETE.
Outputs all manuscript figures in both PDF and PNG.
"""
import argparse,json,itertools,collections,math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from r07_common import *

def pngpdf(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(folder/f'{name}.png',dpi=300,bbox_inches='tight');fig.savefig(folder/f'{name}.pdf',bbox_inches='tight');plt.close(fig)

def boot_avg(df,metric,nboot=2000,seed=2026):
    # One point per independent participant; repeated runs are averaged first.
    v=df.groupby('subject_id')[metric].mean().dropna().to_numpy()
    if not len(v):return [None,None,None]
    rng=np.random.default_rng(seed)
    bs=np.mean(v[rng.integers(0,len(v),(nboot,len(v)))],axis=1)
    return [float(v.mean()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975))]

def records_from_main(root):
    entries=[];freq=[];faith=[];matched=[];file_count=0
    for d in sorted((root/'01_MAIN').glob('**/DONE.json')):
        for f in d.parent.glob('*.json'):
            if f.name in ('DONE.json','JOB_INFO.json','PROGRESS.json'):continue
            rec=json.loads(f.read_text());file_count+=1
            for draw in rec['draws']:
                base={k:rec[k] for k in ['condition','subject_id','repeat','fold','seed']}
                for method,scores in draw['ranks'].items():
                    entries.append({**base,'draw':draw['draw'],'method':method,'scores':np.asarray(scores,float),'top1':int(np.argmax(scores)),'input_magnitude':draw.get('input_magnitude',{}).get(method,np.nan),'score_magnitude':draw.get('score_magnitude',{}).get(method,np.nan)})
                for b in draw.get('band_occlusion',[]):freq.append({**base,**b})
                for method,values in draw.get('matched_dose_scores',{}).items():
                    for channel,value in enumerate(values):
                        matched.append({**base,'draw':draw['draw'],'method':method,'channel':channel,'matched_abs_p_change':float(value),'matched_input_L1':float(draw['matched_dose_L1'][channel])})
                for method,curve in draw.get('faithfulness',{}).items():faith.append({**base,'method':method,'deletion_auc':curve['deletion_auc'],'insertion_auc':curve['insertion_auc'],'control':'ranked'})
                for curve in draw.get('random_faithfulness',[]):faith.append({**base,'method':'random','deletion_auc':curve['deletion_auc'],'insertion_auc':curve['insertion_auc'],'control':'random'})
    return pd.DataFrame(entries),pd.DataFrame(freq),pd.DataFrame(faith),pd.DataFrame(matched),file_count

def cross_method(E):
    rows=[];W=[]
    for (condition,sid,rep,fold,seed,draw),g in E.groupby(['condition','subject_id','repeat','fold','seed','draw']):
        scores={r.method:r.scores for r in g.itertuples()}
        keys=list(scores)
        if len(keys)>=4:
            W.append({'condition':condition,'subject_id':sid,'repeat':rep,'fold':fold,'seed':seed,'draw':draw,'kendalls_w':kendall_w(list(scores.values()))})
        for a,b in itertools.combinations(keys,2):
            rows.append({'condition':condition,'subject_id':sid,'repeat':rep,'fold':fold,'seed':seed,'draw':draw,'method_a':a,'method_b':b,'spearman':spearman_scores(scores[a],scores[b]),'top3_overlap':overlap(scores[a],scores[b])})
    return pd.DataFrame(rows),pd.DataFrame(W)

def within_method(E):
    types=[('window_resamples',['condition','subject_id','repeat','fold','seed','method'],'draw'),('model_seeds',['condition','subject_id','repeat','fold','draw','method'],'seed'),('outer_repeats',['condition','subject_id','seed','draw','method'],'repeat')]
    rows=[]
    for kind,groupcols,within in types:
        for key,g in E.groupby(groupcols):
            if g[within].nunique()<2:continue
            gs=g.drop_duplicates(subset=[within]).sort_values(within)
            scorelist=[r.scores for r in gs.itertuples()]
            for a,b in itertools.combinations(scorelist,2):
                row=dict(zip(groupcols,key if isinstance(key,tuple) else (key,)))
                row.update({'reliability_axis':kind,'spearman':spearman_scores(a,b),'top3_overlap':overlap(a,b)})
                rows.append(row)
    return pd.DataFrame(rows)

def permutation_W_test(W,E,nperm=1000):
    if W.empty:return {}
    rng=np.random.default_rng(801);ans={}
    for cond,g in E[E.draw==0].groupby('condition'):
        units=[]
        for keys,h in g.groupby(['subject_id','repeat','fold','seed']):
            if h.method.nunique()==4:units.append(np.stack(h.scores.tolist()))
        if not units:continue
        # Sample at most 30 independent participant groups for a feasible null.
        subidx=rng.choice(len(units),min(30,len(units)),replace=False)
        obs=float(np.mean([kendall_w(units[i]) for i in subidx]))
        null=np.empty(nperm)
        for j in range(nperm):
            null[j]=np.mean([kendall_w(np.asarray([r[rng.permutation(19)] for r in units[i]])) for i in subidx])
        ans[cond]={'observed_mean_w':obs,'permutation_null_mean':float(null.mean()),'permutation_p':float((1+np.sum(null>=obs))/(nperm+1)),'n_permutations':nperm,'n_groups':len(subidx),'test':'channel-label permutation within each method ranking'}
    return ans

def shap_records(root):
    records=[]
    for f in sorted((root/'02_SHAP').glob('**/*.json')):
        if f.name in ['DONE.json','PROGRESS.json']:continue
        j=json.loads(f.read_text())
        for k,v in j.get('convergence',{}).items():records.append({'condition':j['condition'],'subject_id':j['participant_id'],'repeat':j['repeat'],'fold':j['fold'],'seed':j['seed'],'comparison':k,**v})
    return pd.DataFrame(records)

def shap_channel_ci(root,out,figdir,nboot=2000):
    allrows=[]
    for p in sorted((root/'02_SHAP').glob('**/*.json')):
        if p.name in ('DONE.json','PROGRESS.json'):continue
        j=json.loads(p.read_text())
        for ns,v in j.get('values',{}).items():
            for i,s in enumerate(v['rank_scores']):
                allrows.append({'condition':j['condition'],'subject_id':j['participant_id'],'repeat':j['repeat'],'fold':j['fold'],'seed':j['seed'],'nsamples':int(ns),'channel':i,'importance':float(s)})
    if not allrows:return None
    df=pd.DataFrame(allrows);df.to_csv(out/'shap_channel_scores.csv',index=False)
    ci=[]
    for (cond,ns),g in df.groupby(['condition','nsamples']):
        a=g.groupby(['subject_id','channel']).importance.mean().unstack('channel').dropna()
        if len(a)<2:continue
        x=a.to_numpy();rng=np.random.default_rng(hashseed('shap_interval',cond,ns))
        b=x[rng.integers(0,len(x),(nboot,len(x)))].mean(axis=1)
        mean=x.mean(axis=0);low=np.quantile(b,.025,axis=0);high=np.quantile(b,.975,axis=0)
        for ch in range(19):ci.append({'condition':cond,'nsamples':ns,'channel':f'Ch{ch+1:02d}','mean':mean[ch],'ci_low':low[ch],'ci_high':high[ch],'n_participants':len(x)})
        if ns==512:
            fig,ax=plt.subplots(figsize=(10,4));xx=np.arange(19)
            ax.bar(xx,mean,yerr=[mean-low,high-mean],capsize=2)
            ax.set_xticks(xx,[f'Ch{k+1:02d}' for k in xx],rotation=60)
            ax.set_ylabel('Mean |SHAP expected-gradients|');ax.set_title(f'{cond}: SHAP channel uncertainty (participant bootstrap)')
            pngpdf(fig,figdir,f'{cond}_SHAP_channel_CI')
    if ci:pd.DataFrame(ci).to_csv(out/'shap_channel_bootstrap_intervals.csv',index=False)
    return df

def rank_ci(E,out,figdir,nboot=2000):
    groups=[]
    for (cond,method),d in E.groupby(['condition','method']):
        # Average across model seeds, repeated folds, and window draws per participant.
        by=collections.defaultdict(list)
        for r in d.itertuples():by[r.subject_id].append(r.scores)
        A=np.stack([np.mean(x,axis=0) for x in by.values()]);rng=np.random.default_rng(33)
        bs=np.mean(A[rng.integers(0,len(A),(nboot,len(A)))],axis=1)
        q1,q2=np.quantile(bs,[.025,.975],axis=0);mean=A.mean(axis=0)
        for ch in range(19):groups.append({'condition':cond,'method':method,'channel':f'Ch{ch+1:02d}','mean_abs_score':mean[ch],'ci_low':q1[ch],'ci_high':q2[ch],'n_participants':len(A)})
        if method=='integrated_gradients':
            fig,ax=plt.subplots(figsize=(10,4));ix=np.arange(19)
            ax.bar(ix,mean,yerr=[mean-q1,q2-mean],capsize=2);ax.set_xticks(ix);ax.set_xticklabels([f'Ch{i+1:02d}' for i in ix],rotation=60)
            ax.set_ylabel('Mean |integrated gradient|');ax.set_title(f'{cond}: participant-clustered 95% rank-score intervals');pngpdf(fig,figdir,f'{cond}_IG_channel_intervals')
    pd.DataFrame(groups).to_csv(out/'channel_rank_bootstrap_intervals.csv',index=False)

def visualize(out,figdir,E,F,Q,C,W,REL,SH):
    if not REL.empty:
        s=REL.groupby(['condition','reliability_axis','method'])['spearman'].mean().reset_index()
        for cond,g in s.groupby('condition'):
            p=g.pivot(index='method',columns='reliability_axis',values='spearman')
            fig,ax=plt.subplots(figsize=(8,3.5));im=ax.imshow(p.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm')
            ax.set_xticks(range(len(p.columns)),p.columns,rotation=20);ax.set_yticks(range(len(p.index)),p.index)
            for i in range(len(p.index)):
                for j in range(len(p.columns)):ax.text(j,i,f'{p.iloc[i,j]:.2f}',ha='center',va='center')
            fig.colorbar(im,ax=ax,label='Mean Spearman correlation');ax.set_title(f'{cond}: within-method reliability');pngpdf(fig,figdir,f'{cond}_within_method_reliability')
    if not C.empty:
        s=C.groupby(['condition','method_a','method_b'])[['top3_overlap','spearman']].mean().reset_index()
        for cond,g in s.groupby('condition'):
            name=g.method_a.str.replace('_',' ')+ ' vs '+g.method_b.str.replace('_',' ')
            fig,ax=plt.subplots(figsize=(10,4.5));ax.barh(name,g.top3_overlap);ax.axvline(9/19,color='black',linestyle='--',label='Chance = 9/19')
            ax.set_xlabel('Top-3 intersection (channels out of 3)');ax.set_xlim(0,3);ax.legend();ax.set_title(f'{cond}: cross-method overlap');pngpdf(fig,figdir,f'{cond}_top3_chance')
    if not Q.empty:
        s=Q.groupby(['condition','method'])[['deletion_auc','insertion_auc']].mean().reset_index()
        for cond,g in s.groupby('condition'):
            fig,ax=plt.subplots(figsize=(9,4));xx=np.arange(len(g));ax.bar(xx-.2,g.deletion_auc,.4,label='Deletion AUC (lower desirable)');ax.bar(xx+.2,g.insertion_auc,.4,label='Insertion AUC (higher desirable)');ax.set_xticks(xx,g.method,rotation=20);ax.set_ylabel('Target-class confidence AUC');ax.set_title(f'{cond}: faithfulness and random-ranking control');ax.legend(fontsize=8);pngpdf(fig,figdir,f'{cond}_deletion_insertion')
    if not F.empty:
        for cond,g in F.groupby('condition'):
            p=g.groupby(['band','channel']).importance.mean().unstack('channel').reindex(BANDS)
            fig,ax=plt.subplots(figsize=(9,3.2));im=ax.imshow(p.to_numpy(),aspect='auto',cmap='viridis');ax.set_yticks(range(len(p)),p.index);ax.set_xticks(range(19),[f'Ch{k+1:02d}' for k in range(19)],rotation=60);fig.colorbar(im,ax=ax,label='Mean |Δ p(class=1)|');ax.set_title(f'{cond}: frequency-band occlusion');pngpdf(fig,figdir,f'{cond}_frequency_occlusion')
    if not SH.empty:
        for cond,g in SH.groupby('condition'):
            p=g.groupby('comparison')['spearman'].agg(['mean','std']).reset_index();fig,ax=plt.subplots(figsize=(7,4));ax.bar(p.comparison,p['mean'],yerr=p['std'],capsize=4);ax.set_ylim(-1,1);ax.set_ylabel('Mean Spearman rank correlation');ax.set_title(f'{cond}: SHAP expected-gradients sampling convergence');pngpdf(fig,figdir,f'{cond}_SHAP_convergence')

def retrain_summary(root,out,figdir):
    rows=[]
    for f in (root/'04_RETRAIN').glob('**/test_subject_predictions.csv'):
        d=pd.read_csv(f);parts=f.parts
        mode=f.parent.name
        c=f.parent.parent.parent.name
        match=__import__('re').search(r'rep(\d+)_fold(\d+)_seed(\d+)',str(f))
        if not match:continue
        rep,fold,seed=map(int,match.groups())
        for r in d.itertuples():rows.append({'condition':c,'repeat':rep,'fold':fold,'seed':seed,'mode':mode,'subject_id':r.subject_id,'label':int(r.label),'prob':float(r.mean_probability)})
    if not rows:return None
    D=pd.DataFrame(rows);D.to_csv(out/'topk_retrain_subject_predictions.csv',index=False)
    from sklearn.metrics import balanced_accuracy_score,accuracy_score,roc_auc_score
    results=[]
    for (cond,mode,seed),g in D.groupby(['condition','mode','seed']):
        if g.subject_id.duplicated().any():raise RuntimeError(f'Duplicate in retraining summary: {cond} {mode} {seed}')
        y=g.label.to_numpy(int);p=g.prob.to_numpy(float)
        results.append({'condition':cond,'mode':mode,'seed':seed,'n_participants':len(g),'accuracy':float(accuracy_score(y,p>=.5)),'balanced_accuracy':float(balanced_accuracy_score(y,p>=.5)),'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else np.nan})
    res=pd.DataFrame(results);res.to_csv(out/'topk_retrain_metrics.csv',index=False)
    for cond,g in res.groupby('condition'):
        m=g.groupby('mode').balanced_accuracy.mean();fig,ax=plt.subplots(figsize=(6,4));ax.bar(m.index,m.to_numpy());ax.set_ylim(0,1);ax.set_ylabel('Mean held-out participant balanced accuracy');ax.set_title(f'{cond}: retraining after channel removal');pngpdf(fig,figdir,f'{cond}_topk_retraining')
    return res

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    cfg=load_cfg(a.config);root=Path(cfg['out_root']);out=root/'08_FINAL';figdir=out/'figures';out.mkdir(parents=True,exist_ok=True)
    pkg=Path(__file__).resolve().parents[1]
    jobcounts={}
    for name,folder in [('main','01_MAIN'),('shap','02_SHAP'),('validation_ranking','03_VALIDATION_RANK'),('retraining','04_RETRAIN'),('label_random','05_SANITY_LABEL'),('parameter_randomization','06_SANITY_PARAMS')]:
        exp=len(pd.read_csv(pkg/'jobs'/f'R07_{name}_ASSIGNMENTS.csv'))
        got=len(list((root/folder).glob('**/DONE.json')))
        jobcounts[name]={'completed':got,'expected':exp}
    jobcounts['synthetic']={'completed':len(list((root/'07_SYNTHETIC').glob('**/DONE.json'))),'expected':1}
    expected=jobcounts['main']['expected'];actual=jobcounts['main']['completed']
    status='COMPLETE' if all(j['completed']>=j['expected'] for j in jobcounts.values()) else 'PARTIAL'
    if status=='PARTIAL' and not a.allow_partial:
        raise RuntimeError(f'R07 jobs incomplete: {jobcounts}. Use --allow-partial for preliminary reporting.')
    E,F,Q,M,nfiles=records_from_main(root)
    if E.empty:
        write_json(out/'R07_STATUS.json',{'status':status,'completed_main':actual,'expected_main':expected,'message':'No main attribution records'});return
    C,W=cross_method(E);REL=within_method(E);SH=shap_records(root)
    E.drop(columns=['scores']).to_csv(out/'method_records.csv',index=False)
    if not F.empty:F.to_csv(out/'frequency_occlusion.csv',index=False)
    if not Q.empty:Q.to_csv(out/'deletion_insertion.csv',index=False)
    if not M.empty:M.to_csv(out/'matched_dose_control.csv',index=False)
    if not C.empty:C.to_csv(out/'cross_method_agreement.csv',index=False)
    if not W.empty:W.to_csv(out/'kendall_w.csv',index=False)
    if not REL.empty:REL.to_csv(out/'within_method_reliability.csv',index=False)
    if not SH.empty:SH.to_csv(out/'shap_convergence.csv',index=False)
    rank_ci(E,out,figdir,int(cfg['analysis']['participant_bootstrap']))
    shap_channel_ci(root,out,figdir,int(cfg['analysis']['participant_bootstrap']))
    visualize(out,figdir,E,F,Q,C,W,REL,SH)
    P=permutation_W_test(W,E,int(cfg['analysis']['perm_reps']))
    write_json(out/'kendall_w_permutation.json',P)
    re=retrain_summary(root,out,figdir)
    sane=[]
    for p in sorted((root/'06_SANITY_PARAMS').glob('**/sanity.json')):sane.append(json.loads(p.read_text()))
    if sane:pd.DataFrame([{k:v for k,v in j.items() if not isinstance(v,list)} for j in sane]).to_csv(out/'parameter_randomization_sanity.csv',index=False)
    labs=[]
    for p in sorted((root/'05_SANITY_LABEL').glob('**/sanity_attribution.json')):labs.append(json.loads(p.read_text()))
    if labs:write_json(out/'label_randomization_summary.json',{'n_completed_attribution_records':len(labs),'note':'Label-randomized models require independent comparison to their matched trained models; do not interpret this as clinical performance.'})
    synth=[]
    for p in sorted((root/'07_SYNTHETIC').glob('**/synthetic.json')):synth.append(json.loads(p.read_text()))
    if synth:write_json(out/'synthetic_recovery_summary.json',synth)
    summary={'status':status,'job_counts':jobcounts,'main_completed':actual,'main_expected':expected,'participant_files':nfiles,'conditions':sorted(E.condition.unique()),'methods':sorted(E.method.unique()),'chance_top3_overlap':9/19,'shap_jobs_completed':len(list((root/'02_SHAP').glob('**/DONE.json'))),'retrain_jobs_completed':len(list((root/'04_RETRAIN').glob('**/DONE.json'))),'label_randomization_jobs_completed':len(list((root/'05_SANITY_LABEL').glob('**/DONE.json'))),'parameter_randomization_jobs_completed':len(list((root/'06_SANITY_PARAMS').glob('**/DONE.json'))),'synthetic_runs_completed':len(list((root/'07_SYNTHETIC').glob('**/DONE.json'))),'kendall_permutation':P,'not_claimed_complete_without_evidence':True}
    for name,table in [('within_method',REL),('cross_method',C),('deletion_insertion',Q)]:
        if not table.empty:
            summary[name]={cond:{k:float(v) for k,v in g[['spearman','top3_overlap']].mean().items()} if name!='deletion_insertion' else {k:float(v) for k,v in g[['deletion_auc','insertion_auc']].mean().items()} for cond,g in table.groupby('condition')}
    write_json(out/'R07_STATUS.json',summary)
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
