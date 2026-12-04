import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from r04_common import *
def diag_table(meta,task):
 rows=[]
 for dg,g in meta.groupby('diagnosis',dropna=False):
  r={'task':task,'diagnosis':dg,'n':len(g)};vc=g.sex.value_counts(dropna=False)
  for k,v in vc.items():r[f'sex_{k}']=int(v)
  for c in ['age','duration_sec','retention','mmse']:
   x=pd.to_numeric(g[c],errors='coerce').dropna();r[f'{c}_n']=len(x);r[f'{c}_mean']=x.mean() if len(x) else np.nan;r[f'{c}_sd']=x.std(ddof=1) if len(x)>1 else np.nan;r[f'{c}_median']=x.median() if len(x) else np.nan
  rows.append(r)
 return pd.DataFrame(rows)
def pipe(features,seed):
 cat=[c for c in features if c=='sex'];num=[c for c in features if c!='sex'];ct=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat),('num',StandardScaler(),num)],remainder='drop');return Pipeline([('prep',ct),('clf',LogisticRegression(C=1,max_iter=5000,class_weight='balanced',random_state=seed))])
def sex_rule(train,test):
 gm=int(train.y.value_counts().idxmax());m={str(s):int(g.y.value_counts().idxmax()) for s,g in train.groupby('sex',dropna=False)};pred=np.array([m.get(str(s),gm) for s in test.sex],int);K=train.y.nunique()
 if K==2:return pred.astype(float)
 P=np.zeros((len(test),K));P[np.arange(len(test)),pred]=1;return P
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--task',required=True,choices=TASKS);a=ap.parse_args();cfg=load_config(a.config);task=a.task;out=Path(cfg['output_root'])/task/'01_TRIVIAL_METADATA';out.mkdir(parents=True,exist_ok=True);done=out/'DONE.json'
 if done.is_file():print('STAGE 01 ALREADY COMPLETE');return
 meta=load_task_metadata(cfg,task);outer=load_outer(cfg,task);diag_table(meta,task).to_csv(out/'demographics_by_diagnosis.csv',index=False)
 fs={'sex_only':['sex'],'age_only':['age'],'sex_age':['sex','age'],'duration_only':['duration_sec'],'retention_only':['retention'],'mmse_only':['mmse'],'age_sex_mmse':['age','sex','mmse']};res=[];preds=[];missing=[]
 for rep in range(1,11):
  for fold in range(1,6):
   trids,teids=outer_train_test_ids(outer,rep,fold);tr=meta[meta.participant_id.isin(trids)].copy();te=meta[meta.participant_id.isin(teids)].copy();K=int(meta.y.max()+1);major=int(tr.y.value_counts().idxmax());P=np.full(len(te),float(major)) if K==2 else np.eye(K)[np.full(len(te),major)]
   res.append({'task':task,'repeat':rep,'fold':fold,'baseline':'majority',**compute_metrics(te.y,P)})
   if tr.sex.notna().all() and te.sex.notna().all():res.append({'task':task,'repeat':rep,'fold':fold,'baseline':'sex_rule',**compute_metrics(te.y,sex_rule(tr,te))})
   for name,features in fs.items():
    if tr[features].isna().any().any() or te[features].isna().any().any():missing.append({'task':task,'baseline':name,'reason':'missing_values'});continue
    m=pipe(features,2026+rep*10+fold);m.fit(tr[features],tr.y);pro=m.predict_proba(te[features]);PP=pro[:,1] if pro.shape[1]==2 else pro;res.append({'task':task,'repeat':rep,'fold':fold,'baseline':name,**compute_metrics(te.y,PP)});q=te[['participant_id','y']].copy();q['task']=task;q['repeat']=rep;q['fold']=fold;q['baseline']=name
    if pro.shape[1]==2:q['p1']=pro[:,1]
    else:
     for k in range(pro.shape[1]):q[f'p{k}']=pro[:,k]
    preds.append(q)
 R=pd.DataFrame(res);R.to_csv(out/'fold_metrics.csv',index=False);R.groupby('baseline')[['accuracy','balanced_accuracy','macro_f1','auroc','brier','ece','log_loss']].agg(['mean','std']).to_csv(out/'summary.csv')
 if preds:pd.concat(preds,ignore_index=True).to_csv(out/'predictions.csv',index=False)
 pd.DataFrame(missing).drop_duplicates().to_csv(out/'unavailable_baselines.csv',index=False);(out/'missing_covariate_policy.json').write_text(json.dumps({'medication':'UNAVAILABLE unless explicitly present; never inferred','rule':'No diagnosis-derived imputation'},indent=2));done.write_text(json.dumps({'status':'COMPLETE','task':task},indent=2));print('STAGE 01 COMPLETE',out)
if __name__=='__main__':main()
