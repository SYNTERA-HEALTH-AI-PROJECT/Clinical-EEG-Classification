"""Phase10 FAST: fixed-backbone, fold-train-only QC proxy, validation-selected
quality-weighted MEAN of frozen segment probabilities. Exploratory only.
No disease-classifier or EEG-backbone training, test tuning, or resplitting.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score,accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES=['log_median_rms','log_p95_rms','log_median_peak_to_peak',
          'log_median_abs_temporal_diff','log_max_to_median_rms',
          'log_max_diff_to_typical_diff','relative_low_dynamic_channel_fraction',
          'exact_flat_step_fraction','nonfinite_fraction']
ALPHAS=(0.0,1.0,2.0,4.0)   # fixed before any test results of this code


def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()

def stable_seed(*parts):
 return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],'big') % 2**32

def scores(frame,col):
 y=frame.label.astype(int).to_numpy();p=frame[col].astype(float).to_numpy();pr=(p>=.5).astype(int)
 return dict(n=int(len(y)),accuracy=float(accuracy_score(y,pr)),balanced_accuracy=float(balanced_accuracy_score(y,pr)),
             macro_f1=float(f1_score(y,pr,average='macro',zero_division=0)),
             auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None)

def pool(p,q,alpha):
 p=np.asarray(p,dtype=float);q=np.asarray(q,dtype=float)
 if not len(p) or len(p)!=len(q) or not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('Invalid pooled input')
 if alpha==0:w=np.ones_like(q)
 else:w=np.maximum(np.clip(q,0,1),1e-3)**float(alpha)
 w/=w.sum()
 return float(np.dot(w,p)),float(1.0/(len(w)*np.square(w).sum()))

def plot(fig,out,name):
 fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def check_source(a):
 with zipfile.ZipFile(a.phase4b_zip) as z:
  prov=json.loads(z.read('provenance.json'));base=pd.read_csv(io.BytesIO(z.read('OOF_subject_predictions.csv')))
 if sha(a.qc_manifest)!=prov['qc_manifest_sha256'] or sha(a.folds)!=prov['folds_sha256']:
  raise ValueError('Phase4B original hash mismatch for QC or folds')
 return prov,base

def main():
 ap=argparse.ArgumentParser()
 for s in ['features','qc-manifest','folds','logit-cache','phase4b-zip','out']:ap.add_argument('--'+s,required=True)
 ap.add_argument('--shams',type=int,default=30);a=ap.parse_args()
 if not 1<=a.shams<=1000:raise ValueError('Invalid number of sham repetitions')
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 prov,baseline=check_source(a)
 fold=pd.read_csv(a.folds);q=pd.read_csv(a.qc_manifest);ft=pd.read_csv(a.features)
 if len(fold)!=505 or fold.duplicated(['outer_fold','subject_id']).any() or set(fold.outer_fold)!=set(range(1,6)):
  raise ValueError('Original fold count/identity mismatch')
 if (len(q)!=60417 or len(ft)!=60417 or q.duplicated(['subject_id','npz_index']).any() or
    ft.duplicated(['subject_id','npz_index']).any() or int(q.retained_qc.sum())!=54754 or
    q.qc_status.value_counts().to_dict()!={'KEEP_AUDITED':54754,'REJECT_PHASE1':5655,'UNASSESSED':8}):
  raise ValueError('Original QC/features coverage mismatch')
 ids=['subject_id','npz_index','start_sample']
 q=q.merge(ft[ids+FEATURES],on=ids,how='left',validate='one_to_one',indicator=True)
 if not q._merge.eq('both').all() or q[FEATURES].isna().any().any():raise ValueError('QC feature join failed')
 q=q.drop(columns=['_merge']);q=q[q.qc_status.ne('UNASSESSED')].copy()
 idx=pd.read_csv(Path(a.logit_cache)/'index.csv')
 if (len(idx)!=sum(fold.role.isin(['val','test'])) or idx.duplicated(['fold','subject_id']).any() or
     int(idx[idx.role=='test'].n_windows.sum())!=54754 or len(idx[idx.role=='test'])!=101):
  raise ValueError('Missing or incomplete logit cache')
 cachemeta=json.loads((Path(a.logit_cache)/'provenance.json').read_text())
 if cachemeta.get('folds_sha')!=sha(a.folds) or cachemeta.get('qc_sha')!=sha(a.qc_manifest) or cachemeta.get('no_training') is not True:
  raise ValueError('Frozen logit cache provenance mismatch: refuse to analyze')
 baseline=baseline.set_index('subject_id')
 if len(baseline)!=101 or baseline.index.has_duplicates:raise ValueError('Bad Phase4B baseline')
 records=[];chosen=[];perfold=[];sham=[];subjectquality=[]
 for f in range(1,6):
  roles=fold[fold.outer_fold==f].set_index('subject_id').role
  if len(roles)!=101 or roles.isna().any() or set(roles)!={'train','val','test'}:raise ValueError('Invalid fold roles')
  q['current_role']=q.subject_id.map(roles)
  train=q[q.current_role.eq('train')]
  ytrain=train.qc_status.eq('KEEP_AUDITED').astype(int).to_numpy()
  cnt=train.subject_id.value_counts();wt=1/train.subject_id.map(cnt).to_numpy(float);wt*=len(wt)/wt.sum()
  clf=Pipeline([('imp',SimpleImputer(strategy='median')),('scaler',StandardScaler()),
                ('lr',LogisticRegression(C=1.0,solver='lbfgs',max_iter=300,random_state=2026))])
  clf.fit(train[FEATURES].to_numpy(float),ytrain,lr__sample_weight=wt)
  bags={}
  for role in ['val','test']:
   for sid in roles[roles==role].index:
    row=idx[(idx.fold==f)&idx.subject_id.eq(sid)]
    if len(row)!=1 or row.iloc[0].role!=role:raise ValueError(f'Cache role mismatch fold {f} subject {sid}')
    path=Path(a.logit_cache)/row.iloc[0].cache_file
    with np.load(path,allow_pickle=False) as z:
     p=z['prob'];ix=z['index'];st=z['starts'];lab=int(z['label']);savedfold=int(z['fold'])
    qq=q[(q.subject_id==sid)&q.qc_status.eq('KEEP_AUDITED')].sort_values('npz_index')
    if (savedfold!=f or lab!=int(sid.startswith('sz')) or len(p)!=len(qq) or len(p)!=int(row.iloc[0].n_windows) or
        not np.array_equal(ix,qq.npz_index.to_numpy()) or not np.array_equal(st,qq.start_sample.to_numpy())):
     raise ValueError('Window-level QC/logit misalignment for '+sid)
    pp=clf.predict_proba(qq[FEATURES].to_numpy(float))[:,1]
    if not np.isfinite(pp).all():raise ValueError('Nonfinite per-window QC proxy')
    bags[sid]=(p.astype(float),pp.astype(float),lab)
    if role=='test':
     b=baseline.loc[sid]
     if (int(b.fold)!=f or int(b.label)!=lab or int(b.n_windows)!=len(p) or
         abs(p.mean()-float(b.mean_probability))>2e-5 or
         abs(float((p>=.5).mean())-float(b.majority_probability))>2e-5):
      raise ValueError('Frozen Phase4B test predictions not exactly reconstructed for '+sid)
     subjectquality.append(dict(subject_id=sid,fold=f,diagnosis='SZ' if lab else 'HC',
         mean_retained_qc_proxy=float(pp.mean()),median_retained_qc_proxy=float(np.median(pp)),
         n_windows=len(pp)))
  val_ids=roles[roles=='val'].index
  val_list=[]
  for aa in ALPHAS:
   rows=[dict(subject_id=s,label=bags[s][2],probability=pool(bags[s][0],bags[s][1],aa)[0]) for s in val_ids]
   va=pd.DataFrame(rows);sc=scores(va,'probability')
   val_list.append(dict(fold=f,alpha=aa,**sc))
  # Validation balanced accuracy only. Deterministic alpha=0 tie break.
  selected=sorted(val_list,key=lambda r:(-r['balanced_accuracy'],r['alpha']))[0]
  chosen.extend(val_list);perfold.append(dict(fold=f,selected_alpha=selected['alpha'],validation_bac=selected['balanced_accuracy'],n_val=len(val_ids),n_test=sum(roles=='test')))
  print('FOLD',f,'validation-selected alpha',selected['alpha'],'VAL BAC',round(selected['balanced_accuracy'],4),flush=True)
  for sid in roles[roles=='test'].index:
   p,pq,label=bags[sid];old,e0=pool(p,pq,0);new,eff=pool(p,pq,selected['alpha'])
   b=baseline.loc[sid]
   records.append(dict(subject_id=sid,fold=f,label=label,n_windows=len(p),selected_alpha=selected['alpha'],
       mean_probability=old,quality_weighted_probability=new,majority_probability=float(b.majority_probability),
       effective_fraction=eff,mean_retained_quality=float(pq.mean())))
   for repeat in range(a.shams):
    perm=np.random.default_rng(stable_seed('phase10_sham',f,sid,repeat)).permutation(len(pq))
    sham_p,_=pool(p,pq[perm],selected['alpha'])
    sham.append(dict(repeat=repeat,subject_id=sid,fold=f,label=label,probability=sham_p))
  del bags,clf
 oof=pd.DataFrame(records).sort_values('subject_id')
 if len(oof)!=101 or oof.subject_id.duplicated().any() or oof.n_windows.sum()!=54754 or oof.label.sum()!=51:
  raise ValueError('Subject-independent 101 person OOF coverage failed')
 oof.to_csv(out/'phase10_OOF_subject_predictions.csv',index=False)
 pd.DataFrame(chosen).to_csv(out/'validation_alpha_grid.csv',index=False)
 pd.DataFrame(perfold).to_csv(out/'fold_selected_alpha.csv',index=False)
 pd.DataFrame(subjectquality).to_csv(out/'subject_quality_descriptive.csv',index=False)
 sh=pd.DataFrame(sham);sh.to_csv(out/'shuffled_quality_test_controls.csv',index=False)
 met=[]
 for name,col in [('mean_probability','mean_probability'),('majority_voting','majority_probability'),('quality_weighted','quality_weighted_probability')]:
  met.append(dict(method=name,**scores(oof,col)))
 for repeat,g in sh.groupby('repeat'):
  r=scores(g,'probability');met.append(dict(method='shuffled_quality_'+str(repeat),**r))
 metrics=pd.DataFrame(met);metrics.to_csv(out/'protocol_metrics.csv',index=False)
 # Inference: paired SUBJECT resampling, not window pseudo-replication.
 y=oof.label.to_numpy(int);old=(oof.mean_probability.to_numpy()>=.5)==y;new=(oof.quality_weighted_probability.to_numpy()>=.5)==y
 fixed=int((~old & new).sum());harmed=int((old & ~new).sum());d=new.astype(float)-old.astype(float)
 rng=np.random.default_rng(2026);boots=d[rng.integers(0,len(d),(2000,len(d)))].mean(1)
 paired=dict(n_subjects=101,corrected=fixed,harmed=harmed,delta_accuracy=float(d.mean()),ci_low=float(np.quantile(boots,.025)),
  ci_high=float(np.quantile(boots,.975)),exact_mcnemar_p=float(binomtest(min(fixed,harmed),fixed+harmed,.5).pvalue) if fixed+harmed else 1.0,
  inferential_status='EXPLORATORY: repeated development has already inspected the cohort')
 (out/'paired_exploratory.json').write_text(json.dumps(paired,indent=2))
 # Single-value sanity: test score is reconstructed from saved Phase4B frozen window probabilities.
 (out/'provenance.json').write_text(json.dumps(dict(status='EXPLORATORY_NO_NEW_BACKBONE_OR_DISEASE_TRAINING',
  frozen_phase4b_sha256=sha(a.phase4b_zip),fold_sha256=sha(a.folds),qc_sha256=sha(a.qc_manifest),
  feature_cache_sha256=sha(a.features),logit_cache_provenance=json.loads((Path(a.logit_cache)/'provenance.json').read_text()),
  alphas=list(ALPHAS),selection='validation subject-level balanced accuracy, smallest alpha on ties',
  quality_model='per outer fold logistic QC-audit agreement, fitted ONLY on train persons, equal total subject weight',
  qc_target='previous 5-s audit mapped by overlap; not independently validated artifact truth',
  test_sham='within-subject permutation, same validation-selected alpha; not used in tuning',
  warnings=['Both quality model and weighted pooling exploratory on repeatedly inspected ASEEG cohort',
    'No positive disease-performance or clinical EEG signal-quality claim without independent evaluation',
    'Original Strict-QC policy excludes 5,655 rejected and 8 unassessed; all comparison arms use exactly same 54,754 windows',
    'Quality proxy may encode diagnosis-associated differences in signal distributions; see diagnosis/sex group plots']),indent=2))
 # Publication figures (descriptive): each in separate independent plot.
 f,ax=plt.subplots(figsize=(6.5,4.4))
 for name,col in [('Uniform mean','mean_probability'),('QC-weighted mean','quality_weighted_probability'),('Majority','majority_probability')]:
  xx,yy,_=roc_curve(y,oof[col]);ax.plot(xx,yy,label=f'{name} (AUROC {roc_auc_score(y,oof[col]):.3f})')
 ax.plot([0,1],[0,1],'--',label='Chance');ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out subject-level ROC');ax.legend();plot(f,out,'P10_F01_subject_ROC')
 f,ax=plt.subplots(figsize=(5.5,5.2));ax.scatter(oof.mean_probability,oof.quality_weighted_probability,alpha=.7)
 ax.plot([0,1],[0,1],'--');ax.axhline(.5,ls=':');ax.axvline(.5,ls=':');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Uniform mean probability',ylabel='QC-weighted mean probability',title='Matched subject decisions');plot(f,out,'P10_F02_paired_probabilities')
 f,ax=plt.subplots(figsize=(5.8,4));tab=pd.DataFrame(perfold);ax.bar([str(x) for x in tab.fold],tab.selected_alpha);ax.set(xlabel='Held-out fold',ylabel='Validation-selected alpha',title='QC weighting selected only on validation');plot(f,out,'P10_F03_validation_alpha')
 gr=oof.assign(group=np.where(y==1,'SZ','HC')).groupby('group').mean_retained_quality
 f,ax=plt.subplots(figsize=(5.2,4));ax.boxplot([gr.get_group(g).to_numpy() for g in ['HC','SZ']],tick_labels=['HC','SZ']);ax.set(ylabel='Mean QC-audit agreement per subject',title='Residual quality distribution after Strict QC');plot(f,out,'P10_F04_retained_quality_groups')
 for name,col in [('Uniform','mean_probability'),('QC-weighted','quality_weighted_probability')]:
  cm=confusion_matrix(y,(oof[col]>=.5).astype(int),labels=[0,1]);f,ax=plt.subplots(figsize=(4.7,4.3));im=ax.imshow(cm,cmap='Blues')
  for i in range(2):
   for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
  ax.set_xticks([0,1],['HC','SZ']);ax.set_yticks([0,1],['HC','SZ']);ax.set(xlabel='Predicted',ylabel='Actual',title=name+' subject-level confusion');f.colorbar(im,ax=ax);plot(f,out,'P10_F05_'+name.replace('-','_')+'_confusion')
 # Publication table fragment to paste inside main.tex (no novel significance assertion).
 main=metrics[metrics.method.isin(['mean_probability','majority_voting','quality_weighted'])]
 with open(out/'copy_inside_main_tex_phase10.tex','w') as fp:
  fp.write('\\begin{table}[t]\n\\centering\n\\caption{Exploratory subject-level frozen-backbone pooling on the same 101 held-out ASEEG participants and 54,754 Strict-QC windows. The QC exponent was selected on each fold\'s validation participants only.}\n\\label{tab:phase10_pool}\n\\begin{tabular}{lrrrr}\n\\hline\nMethod & Acc. (\\%) & BAcc. (\\%) & Macro-F1 (\\%) & AUROC \\\\\n\\hline\n')
  for row in main.itertuples(index=False):
   fp.write(f'{row.method.replace("_"," ")} & {100*row.accuracy:.2f} & {100*row.balanced_accuracy:.2f} & {100*row.macro_f1:.2f} & {row.auroc:.3f} \\\\\n')
  fp.write('\\hline\n\\end{tabular}\n\\end{table}\n')
 print('RESULTS:',metrics.head(3).to_string(index=False),flush=True)
 print('PAIRED exploratory:',paired,flush=True)
 print('PAPER: 6 plots each in PNG 300dpi and SVG; CSV and copy-ready TeX in',out,flush=True)
if __name__=='__main__':main()
