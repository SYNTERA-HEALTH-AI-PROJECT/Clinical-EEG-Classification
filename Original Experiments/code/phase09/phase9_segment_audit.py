"""Phase 11B: strict held-out, no-training, exact uniform-pool segment deletion.
A model-output attribution sanity check; NOT SHAP and NOT proof of physiological causality.
Quality uses Phase9 held-out QC-agreement proxy, NOT the separately refitted P10 proxy.
Pre-fixed removal fraction 10%, fixed 100 within-person random replicates.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def seed(*values):return int.from_bytes(hashlib.sha256('|'.join(map(str,values)).encode()).digest()[:8],'big')%2**32
def plot(fig,out,n):
 fig.tight_layout();fig.savefig(out/(n+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(n+'.svg'),bbox_inches='tight');plt.close(fig)
def summarize(frame,col):
 y=frame.label.to_numpy(int);p=frame[col].to_numpy(float);pr=(p>=.5).astype(int)
 return {'method':col,'n':len(y),'correct':int((pr==y).sum()),'accuracy':float(accuracy_score(y,pr)),'balanced_accuracy':float(balanced_accuracy_score(y,pr)),'macro_f1':float(f1_score(y,pr,average='macro',zero_division=0)),'auroc':float(roc_auc_score(y,p))}
def readzipcsv(z,name):return pd.read_csv(io.BytesIO(z.read(name)))
def remove(p, ids):
 keep=np.ones(len(p),dtype=bool);keep[ids]=False
 if not keep.any():raise ValueError('Empty bag after removal')
 return float(p[keep].mean())
def group_effects(a):
 aa=a[['subject_id','label','fold','baseline','remove_low_quality','remove_high_support','random_average']].copy()
 f=np.stack([((aa.remove_low_quality>=.5).astype(int)==aa.label).astype(int),((aa.baseline>=.5).astype(int)==aa.label).astype(int)],axis=1)
 diff=f[:,0]-f[:,1];rng=np.random.default_rng(2026)
 vals=diff[rng.integers(0,len(diff),(2000,len(diff)))].mean(axis=1)
 return {'delta_accuracy_low_quality_minus_uniform':float(diff.mean()),'paired_subject_bootstrap95':np.percentile(vals,[2.5,97.5]).tolist(),'inferential_status':'Exploratory: ASEEG previously inspected, no new inference claim'}
def main():
 p=argparse.ArgumentParser()
 for n in ['phase10','phase9','logit-cache','out']:p.add_argument('--'+n,required=True)
 p.add_argument('--random-repeats',type=int,default=100);a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if not 10<=a.random_repeats<=1000:raise ValueError('Bad random repeats')
 with zipfile.ZipFile(a.phase10) as z:
  if z.testzip() is not None:raise ValueError('Corrupt Phase10 ZIP')
  oof=readzipcsv(z,'phase10_OOF_subject_predictions.csv');p10=json.loads(z.read('provenance.json'))
 with zipfile.ZipFile(a.phase9) as z:
  if z.testzip() is not None:raise ValueError('Corrupt Phase9 ZIP')
  qq=readzipcsv(z,'phase9B/quality_proxy_OOF_windows.csv');p9=json.loads(z.read('phase9B/quality_proxy_provenance.json'))
  groups=readzipcsv(z,'phase9A/qc_subject_model_relationship.csv')
 cachedir=Path(a.logit_cache);idx=pd.read_csv(cachedir/'index.csv');cachemeta=json.loads((cachedir/'provenance.json').read_text())
 if cachemeta!=p10['logit_cache_provenance']:raise ValueError('Phase10 cache metadata does not match submitted result')
 if p9.get('original_fold_sha256')!=cachemeta['folds_sha']:raise ValueError('Phase9 / Phase10 fold hashes differ')
 if len(oof)!=101 or not oof.subject_id.is_unique or oof.label.sum()!=51 or oof.n_windows.sum()!=54754:raise ValueError('Bad Phase10 OOF')
 if len(qq)!=60409 or qq.qc_status.value_counts().to_dict()!={'KEEP_AUDITED':54754,'REJECT_PHASE1':5655}:raise ValueError('Bad Phase9 OOF coverage')
 keys=['subject_id','npz_index','start_sample']
 if qq.duplicated(keys).any() or qq.audit_keep_proxy_score.isna().any() or ((qq.audit_keep_proxy_score<0)|(qq.audit_keep_proxy_score>1)).any():raise ValueError('Invalid quality data')
 qq=qq[qq.qc_status.eq('KEEP_AUDITED')].copy()
 qdict={sid:g.set_index('npz_index') for sid,g in qq.groupby('subject_id')}
 index=idx[idx.role.eq('test')].set_index('subject_id')
 if len(index)!=101 or not index.index.is_unique or int(index.n_windows.sum())!=54754 or set(index.index)!=set(oof.subject_id):raise ValueError('Bad TEST cache index')
 groups=groups.set_index('subject_id')
 if set(oof.subject_id)!=set(groups.index):raise ValueError('Missing sex/diagnosis metadata')
 records=[];perseg=[];randrecords=[];k_fraction=.10
 for row in oof.itertuples(index=False):
  sid=row.subject_id;f=int(row.fold);ir=index.loc[sid]
  if int(ir.fold)!=f or int(ir.label)!=int(row.label):raise ValueError('Index label/fold mismatch '+sid)
  with np.load(cachedir/ir.cache_file,allow_pickle=False) as b:
   prob=b['prob'].astype('float64');ix=b['index'].astype('int64');starts=b['starts'].astype('int64');lab=int(b['label']);savedfold=int(b['fold'])
  if len(prob)!=int(row.n_windows) or lab!=int(row.label) or savedfold!=f or not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any() or len(np.unique(ix))!=len(ix):raise ValueError('Invalid cached segment values '+sid)
  qu=qdict[sid].loc[ix]
  if not np.array_equal(qu.start_sample.to_numpy(dtype='int64'),starts) or not qu.fold.eq(f).all() or not qu.label.eq(lab).all():raise ValueError('Unaligned QC proxy '+sid)
  quality=qu.audit_keep_proxy_score.to_numpy(float);base=prob.mean()
  if abs(base-float(row.mean_probability))>2e-5:raise ValueError('Phase10 mean reproduction failed '+sid)
  if abs((prob>=.5).mean()-float(row.majority_probability))>2e-5:raise ValueError('Phase10 majority reproduction failed '+sid)
  n=len(prob);k=max(1,int(np.ceil(k_fraction*n)))
  if n<4 or k>=n:raise ValueError('Invalid deletion sample size '+sid)
  pred=int(base>=.5);support=prob if pred else 1-prob
  top=np.argsort(-support,kind='stable')[:k];low=np.argsort(quality,kind='stable')[:k]
  after_top=remove(prob,top);after_low=remove(prob,low)
  rr=[]
  for r in range(a.random_repeats):
   rng=np.random.default_rng(seed('phase11_delete',sid,f,r))
   val=remove(prob,rng.choice(n,size=k,replace=False));rr.append(val)
   randrecords.append({'subject_id':sid,'fold':f,'repeat':r,'probability':val})
  rr=np.asarray(rr)
  sign=1 if pred else -1
  conf=lambda x: float(x if pred else 1-x)
  rho=spearmanr(quality,support).statistic if np.std(quality)>1e-12 and np.std(support)>1e-12 else np.nan
  records.append({'subject_id':sid,'fold':f,'label':lab,'sex':str(groups.loc[sid,'sex']),'diagnosis':str(groups.loc[sid,'diagnosis']),
                  'n_windows':n,'removed_n':k,'baseline':base,'remove_low_quality':after_low,'remove_high_support':after_top,
                  'random_average':float(rr.mean()),'random_sd':float(rr.std()),'baseline_predicted_class':pred,
                  'conf_delta_low_q':conf(after_low)-conf(base),'conf_delta_high_support':conf(after_top)-conf(base),
                  'conf_delta_random':float(np.mean([conf(z)-conf(base) for z in rr])),
                  'quality_support_spearman':rho,'mean_quality':quality.mean(),'retention_rate':float(groups.loc[sid,'retention_rate'])})
  # exact leave-one-out formula for UNIFORM arithmetic pooling; model predicted class, NOT ground truth
  leave_one_out=sign*(prob-base)/(n-1)
  assert np.allclose(base-(prob.sum()-prob)/(n-1),(prob-base)/(n-1))
  perseg.extend({'subject_id':sid,'fold':f,'npz_index':int(ix[j]),'start_sample':int(starts[j]),'label':lab,
                 'segment_probability':float(prob[j]),'heldout_qc_proxy':float(quality[j]),
                 'predicted_class_support_loo':float(leave_one_out[j])} for j in range(n))
 res=pd.DataFrame(records).sort_values('subject_id');assert len(res)==101 and res.n_windows.sum()==54754
 per=pd.DataFrame(perseg);assert len(per)==54754 and per.duplicated(['subject_id','npz_index']).sum()==0
 per.to_csv(out/'phase11_segment_exact_uniform_influence.csv',index=False)
 res.to_csv(out/'phase11_subject_deletion.csv',index=False)
 pd.DataFrame(randrecords).to_csv(out/'phase11_random_controls.csv',index=False)
 metrics=pd.DataFrame([summarize(res,s) for s in ['baseline','remove_low_quality','remove_high_support','random_average']]);metrics.to_csv(out/'phase11_deletion_metrics.csv',index=False)
 diag=group_effects(res);(out/'phase11_paired_exploratory.json').write_text(json.dumps(diag,indent=2))
 fig,ax=plt.subplots(figsize=(7.5,4.4));ax.scatter(res.baseline,res.remove_low_quality,alpha=.7);ax.plot([0,1],[0,1],linestyle='--');ax.axvline(.5,linestyle=':');ax.axhline(.5,linestyle=':');ax.set(xlabel='Unmodified all-window mean',ylabel='After deleting bottom 10% QC proxy',title='Prespecified low-QC deletion, held-out subjects');plot(fig,out,'P11_F03_subject_lowquality_deletion')
 fig,ax=plt.subplots(figsize=(8,4.3))
 vals=[res.conf_delta_high_support,res.conf_delta_low_q,res.conf_delta_random];ax.boxplot(vals,tick_labels=['Top model support','Lowest 10% QC','Random 10%'],showfliers=False);ax.axhline(0,linestyle='--');ax.set(ylabel='Change in original predicted-class probability',title='Segment deletion: whole-subject arithmetic mean');plot(fig,out,'P11_F04_segment_deletion')
 fig,ax=plt.subplots(figsize=(7.5,4.3));ax.hist(res.quality_support_spearman.dropna(),bins=16);ax.axvline(0,linestyle='--');ax.set(xlabel='Within-subject Spearman: QC proxy vs model support',ylabel='Participants',title='Is QC-agreement aligned with diagnostic model support?');plot(fig,out,'P11_F05_quality_support_correlation')
 fig,ax=plt.subplots(figsize=(6.8,4))
 for name,g in res.groupby('diagnosis'):
  ax.scatter(g.mean_quality,g.conf_delta_low_q,label=name,alpha=.8)
 ax.axhline(0,linestyle='--');ax.set(xlabel='Subject mean held-out audit-keep proxy',ylabel='Predicted-class confidence change after QC deletion',title='Check diagnosis-linked differences');ax.legend();plot(fig,out,'P11_F06_quality_diagnosis_check')
 manifest={'scope':'EXPLORATORY POSTHOC, previously inspected ASEEG','n_subjects':101,'all_used_windows':54754,'random_repeats_per_subject':a.random_repeats,
 'removal_rule':'10% fixed before reading per-window predictions; top support chosen by model predicted class, bottom QC by Phase9 OOF audit-agreement probability',
 'quality_model':'Phase9 original TEST-OOF QC proxy; NOT Phase10 separate train-refit QC proxy',
 'interpretation':'Exact leave-one-out is mathematically exact for arithmetic uniform pooling, not MTDNet raw-input feature attribution; top-support deletion is algebraically designed to lower that class confidence.',
 'provenance':{'p10_sha256':sha(a.phase10),'p9_sha256':sha(a.phase9),'cache':cachemeta},'ADFTD':'still pending download; not evaluated'}
 (out/'provenance.json').write_text(json.dumps(manifest,indent=2))
 # Directly insertable only after inspecting this new actual result.
 tex=r'''% Phase11 exploratory: held-out individual (not correlated segments) is unit of analysis.
\begin{table}[t]
\centering
\caption{Descriptive subject-level deletion sensitivity of frozen MTDNet uniform pooling. The same 101 held-out individuals and 54,754 Strict-QC windows are used. Removed fraction: 10\%. These post-hoc results are exploratory.}
\label{tab:phase11_deletion}
\begin{tabular}{lrrrr}
\hline
Pooling condition & Accuracy (\%) & Balanced acc. (\%) & Macro-F1 (\%) & AUROC \\
\hline
'''
 for r in metrics.itertuples(index=False):
  tex+=f'{r.method.replace("_"," ").capitalize()} & {100*r.accuracy:.2f} & {100*r.balanced_accuracy:.2f} & {100*r.macro_f1:.2f} & {r.auroc:.4f} '+r'\\'+'\n'
 tex+='\\hline\n\\end{tabular}\n\\end{table}\n'
 (out/'copy_inside_main_tex_phase11.tex').write_text(tex)
 print('PASS Phase11B:',len(res),'individuals,',len(per),'aligned frozen segments, no training')
 print(metrics.to_string(index=False));print('Paired exploratory:',diag)
if __name__=='__main__':main()
