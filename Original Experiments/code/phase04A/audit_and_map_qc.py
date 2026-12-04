"""Phase 4 foundation: frozen OOF sex audit and deterministic Phase1-to-Phase2 QC mapping.
Does NOT train, tune thresholds, change frozen folds, or certify artifact-free EEG.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, roc_auc_score

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 return h.hexdigest()

def metric(g,col):
 y=g.label.to_numpy(int); p=g[col].to_numpy(float); pred=(p>=.5).astype(int)
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {'n':len(g),'n_HC':int((y==0).sum()),'n_SZ':int((y==1).sum()),'accuracy':float(accuracy_score(y,pred)),
  'balanced_accuracy':float(balanced_accuracy_score(y,pred)) if len(set(y))==2 else None,
  'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
  'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,
  'sensitivity_SZ':float(tp/(tp+fn)) if tp+fn else None,'specificity_HC':float(tn/(tn+fp)) if tn+fp else None,
  'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def main():
 p=argparse.ArgumentParser()
 for arg in ('oof','folds','old-qc','segments','subject-manifest','out'):p.add_argument('--'+arg,required=True)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 oof=pd.read_csv(a.oof); f=pd.read_csv(a.folds); q=pd.read_csv(a.old_qc); seg=pd.read_csv(a.segments); sm=pd.read_csv(a.subject_manifest)
 assert len(oof)==101 and not oof.subject_id.duplicated().any(), 'OOF must contain 101 unique subjects'
 test=f[f.role=='test'].copy();assert len(test)==101 and not test.subject_id.duplicated().any(), 'Bad test folds'
 z=oof.merge(test[['subject_id','outer_fold','sex','age','diagnosis']],on='subject_id',how='left',validate='one_to_one',indicator=True)
 assert z._merge.eq('both').all() and (z.fold==z.outer_fold).all() and (z.label==(z.diagnosis=='SZ').astype(int)).all(), 'Fold or diagnosis mismatch'
 assert z.sex.notna().all(), 'Missing sex'
 z.drop(columns=['_merge'],inplace=True);z.to_csv(out/'OOF_with_sex.csv',index=False)
 rows=[]
 for method in ('mean_probability','majority_probability'):
  for sex,g in [('ALL',z),*list(z.groupby('sex'))]:
   rows.append({'method':method,'sex':sex,**metric(g,method)})
 pd.DataFrame(rows).to_csv(out/'sex_stratified_metrics.csv',index=False)
 # QC map: for every 1-second [start,start+128) window, require full coverage
 # by old audited 5-second EC epochs and that all overlapping epochs were retained.
 q=q[q.condition.astype(str).str.upper()=='EC'].copy()
 assert {'subject_id','start_sec','retained'}.issubset(q.columns)
 q['start_sample']=(pd.to_numeric(q.start_sec)*128).round().astype('int64')
 q['end_sample']=q.start_sample+5*128
 assert not q.duplicated(['subject_id','start_sample']).any(), 'Duplicate Phase1 epoch'
 assert set(sm.subject_id)==set(oof.subject_id), 'Manifest subject mismatch'
 assert set(seg.subject_id)==set(sm.subject_id), 'Segment manifest subject mismatch'
 assert {'subject_id','start_sample','npz_index','retained'}.issubset(seg.columns)
 assert not seg.duplicated(['subject_id','npz_index']).any(), 'Duplicate segment index'
 assert seg.retained.astype(bool).all(), 'Expected original all-window manifest'
 rows=[]
 for sid,g in seg.groupby('subject_id',sort=False):
  epochs=q[q.subject_id==sid].sort_values('start_sample')
  if epochs.empty:raise ValueError(f'No audited EC epochs for {sid}')
  intervals=list(epochs[['start_sample','end_sample','retained']].itertuples(index=False,name=None))
  for r in g.itertuples(index=False):
   start=int(r.start_sample);end=start+128
   overlapping=[(int(lo),int(hi),bool(keep)) for lo,hi,keep in intervals if lo<end and hi>start]
   # Calculate union coverage, not just whether one audit epoch happens to overlap.
   cursor=start
   for lo,hi,_ in sorted(overlapping):
    if lo>cursor:break
    cursor=max(cursor,min(end,hi))
    if cursor>=end:break
   covered=cursor>=end
   keep=covered and bool(overlapping) and all(keep for _,_,keep in overlapping)
   status=('KEEP_AUDITED' if keep else ('UNASSESSED' if not covered else 'REJECT_PHASE1'))
   rows.append({'subject_id':sid,'npz_index':int(r.npz_index),'start_sample':start,'fold':int(r.fold),
    'label':int(r.label),'qc_status':status,'retained_qc':int(keep),'overlap_old_epochs':len(overlapping)})
 mapped=pd.DataFrame(rows);mapped.to_csv(out/'qc_mapped_segment_manifest.csv',index=False)
 assert len(mapped)==len(seg) and not mapped.duplicated(['subject_id','npz_index']).any()
 summary=mapped.groupby(['subject_id','label','qc_status']).size().unstack(fill_value=0)
 for c in ('KEEP_AUDITED','REJECT_PHASE1','UNASSESSED'):
  if c not in summary:summary[c]=0
 summary=summary.reset_index();summary['total']=summary[['KEEP_AUDITED','REJECT_PHASE1','UNASSESSED']].sum(axis=1)
 summary['retention_rate']=summary.KEEP_AUDITED/summary.total
 assert summary.total.sum()==len(seg)
 assert (summary.KEEP_AUDITED>0).all(),'QC produced an empty subject: review, do not silently drop'
 summary=summary.merge(test[['subject_id','sex','diagnosis']],on='subject_id',validate='one_to_one')
 summary.to_csv(out/'qc_subject_retention.csv',index=False)
 mapped.groupby('qc_status').size().rename('count').to_csv(out/'qc_status_counts.csv')
 summary.groupby(['diagnosis','sex']).agg(n=('subject_id','size'),mean_retention=('retention_rate','mean'),min_retention=('retention_rate','min'),max_retention=('retention_rate','max')).to_csv(out/'qc_group_retention.csv')
 config={'status':'qc_mask_mapping_only_no_model_training','source_policy':'Phase1 5-second EC epoch decisions mapped by exact temporal overlap to Phase2 1-second/0.5-second-hop windows',
  'partial_overlap':'reject if any overlapping audited epoch rejected','uncovered_window':'UNASSESSED, excluded by strict mask',
  'warning':'Phase1 QC masks are a sensitivity policy; not evidence of complete artifact removal. Inspect flagged data and verify original units/referencing.',
  'sha256':{k:digest(getattr(a,k.replace('-','_'))) for k in ('oof','folds','old-qc','segments','subject-manifest')},
  'counts':{k:int(v) for k,v in mapped.qc_status.value_counts().items()},'n_subjects':len(summary),'n_windows':len(mapped)}
 (out/'audit_provenance.json').write_text(json.dumps(config,indent=2));print(json.dumps(config,indent=2));print(pd.DataFrame(rows).groupby('qc_status').size())
 print(pd.DataFrame(pd.read_csv(out/'sex_stratified_metrics.csv')).to_string(index=False))
if __name__=='__main__':main()
