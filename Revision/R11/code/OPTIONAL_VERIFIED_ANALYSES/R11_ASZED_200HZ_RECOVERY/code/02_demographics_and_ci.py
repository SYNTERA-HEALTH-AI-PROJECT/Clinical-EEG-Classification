"""Descriptive age/sex confound baseline and bootstrap uncertainty; participant unit only.
Never fit imputer/scaler using held-out participants; no IQ/medication fields are invented.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score

HERE=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args()
 cfg=json.loads(Path(a.config).read_text());root=Path(cfg['output_root']);root.joinpath('REPORT/ASZED_200').mkdir(parents=True,exist_ok=True)
 m= pd.read_csv(root/'PREPARED/ASZED_153/MANIFEST.csv',dtype={'participant_id':str,'diagnosis':str})
 labels=pd.read_csv(HERE.parent/'reference/ASZED_SOURCE_LABELS.csv',dtype={'subject_id':str}).fillna('')
 d=m[['participant_id','diagnosis']].merge(labels[['subject_id','age','gender']],left_on='participant_id',right_on='subject_id',validate='one_to_one')
 if len(d)!=73:raise RuntimeError('Demographic audit participant ID mismatch')
 d['age']=pd.to_numeric(d.age,errors='coerce');d['gender']=d.gender.replace({'':'unknown'})
 y=(d.diagnosis=='SZ').astype(int).to_numpy();d['prob_sz_age_sex_OOF']=np.nan
 for i,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2026+1).split(d,y),1):
  pre=ColumnTransformer([('age',Pipeline([('median',SimpleImputer(strategy='median')),('standard',StandardScaler())]),['age']),('gender',OneHotEncoder(handle_unknown='ignore'),['gender'])])
  mod=Pipeline([('preprocessor_train_fold_only',pre),('classifier',LogisticRegression(class_weight='balanced',max_iter=1000,random_state=2026))])
  mod.fit(d.iloc[tr][['age','gender']],y[tr]);d.loc[te,'prob_sz_age_sex_OOF']=mod.predict_proba(d.iloc[te][['age','gender']])[:,1]
 pp=d.prob_sz_age_sex_OOF.to_numpy();scores={'n':len(d),'n_age_missing':int(d.age.isna().sum()),'gender_counts':d.gender.value_counts().to_dict(),
  'accuracy':float(accuracy_score(y,pp>=.5)),'balanced_accuracy':float(balanced_accuracy_score(y,pp>=.5)),
  'auroc':float(roc_auc_score(y,pp)),'protocol':'5-fold subject-stratified OOF, fold-train-only imputation and normalization',
  'interpretation':'Exploratory demographic-only comparator; confounding cannot be ruled out by a model without demographic improvement.'}
 out=root/'REPORT/ASZED_200';d.to_csv(out/'AGE_SEX_OOF_PREDICTIONS.csv',index=False)
 (out/'AGE_SEX_BASELINE.json').write_text(json.dumps(scores,indent=2,ensure_ascii=False))
 print('AGE/SEX OOF BASELINE:',scores,flush=True)
 # Ensemble 3 seed repeated CV participant predictions (held out in each fold). Only report full 73 after 15/15.
 report=root/'REPORT/ASZED_153/CV_REPORT.json'
 if not report.exists():print('MTDNet model results not yet available');return
 rep=json.loads(report.read_text());
 if rep.get('reporting_status')!='COMPLETE_EXPLORATORY':print('MTDNet report partial; bootstrap skipped');return
 pfile=root/'REPORT/ASZED_153/OUT_OF_FOLD_PARTICIPANT_MEANS.csv'
 pred=pd.read_csv(pfile);assert len(pred)==73 and pred.participant_id.nunique()==73
 truth=pred.y_true.to_numpy(int);predprob=pred.p1.to_numpy(float)
 if np.bincount(truth,minlength=2).tolist()!=[24,49]:raise RuntimeError('Final prediction group counts differ from QC')
 rng=np.random.default_rng(8172);n=int(a.bootstrap);ix0=np.flatnonzero(truth==0);ix1=np.flatnonzero(truth==1)
 samples=[]
 for _ in range(n):
  idx=np.r_[rng.choice(ix0,len(ix0),replace=True),rng.choice(ix1,len(ix1),replace=True)]
  yt=truth[idx];pt=predprob[idx];samples.append([accuracy_score(yt,pt>=.5),balanced_accuracy_score(yt,pt>=.5),roc_auc_score(yt,pt)])
 data=np.asarray(samples)
 conf={k:[float(np.quantile(data[:,j],.025)),float(np.quantile(data[:,j],.975))] for j,k in enumerate(['accuracy','balanced_accuracy','auroc'])}
 output={'status':'COMPLETE_EXPLORATORY','subjects':73,'n_folds':5,'n_seeds':3,'participant_stratified_bootstrap_resamples':n,'ci95':conf,
  'note':'CI conditional on fixed data, repeated model seeds and 73 source-site participants; not a generalization CI to independent clinical sites.'}
 (out/'MTDNET_SAME_DEVICE_CI95.json').write_text(json.dumps(output,indent=2))
 print('MTDNet 95% participant cluster CI:',output,flush=True)
if __name__=='__main__':main()
