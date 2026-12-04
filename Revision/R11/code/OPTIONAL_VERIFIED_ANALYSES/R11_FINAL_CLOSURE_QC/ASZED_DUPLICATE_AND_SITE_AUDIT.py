#!/usr/bin/env python3
"""R11 final *read-only* ASZED integrity and site-proxy audit.

Does not train, overwrite previous data, change labels or mask duplicates.
Can run directly on archived R11_V5_REVIEW_RESULTS.zip (metadata-only mode),
or on existing ASEEG2 V5 directory with the original .npz caches for amplitude checks.
"""
from __future__ import annotations
import argparse, json, csv, zipfile, io, hashlib, math, collections, os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score

METADATAS = {
 'header': 'AUDIT/ASZED_153_CHANNEL_HEADER_AUDIT.csv',
 'dups': 'AUDIT/ASZED_153_CROSS_SUBJECT_EXACT_DUPLICATE_WINDOWS.csv',
 'labels': 'AUDIT/ASZED_SOURCE_LABELS.csv',
 'prep': 'AUDIT/ASZED_153_PREPARE_STATUS.json',
 'integrity': 'AUDIT/ASZED_153_SIGNAL_INTEGRITY.json',
}

def load(v5root: Path | None, archive: Path | None, name: str):
 rel=METADATAS[name]
 if v5root and (v5root/rel).is_file():return (v5root/rel).read_bytes()
 if archive and archive.is_file():
  with zipfile.ZipFile(archive) as z:return z.read(rel)
 raise FileNotFoundError(f'Cannot read {rel}. Specify --v5-root or --v5-zip (the original V5 archive)')

def tab(root, archive, key):return pd.read_csv(io.BytesIO(load(root,archive,key)), dtype={'participant_id':str})

def groups(pairs):
 parent={}
 def find(v):
  parent.setdefault(v,v)
  if parent[v]!=v:parent[v]=find(parent[v])
  return parent[v]
 def union(a,b):parent[find(a)]=find(b)
 for a,b in pairs:union(str(a),str(b))
 g=collections.defaultdict(set)
 for v in parent:g[find(v)].add(v)
 return sorted((sorted(group) for group in g.values()),key=lambda s:(-len(s),s[0]))

def site_predictions(df,source_col,seed=4276):
 """Honest 5-fold out-of-fold, training-only source-fraction predictor.
 Uses *only* acquisition metadata, never EEG. This is a confound stress test,
 not a clinical classifier and not external validation.
 """
 df=df.sort_values('participant_id').reset_index(drop=True)
 if len(df)<10 or df.diagnosis.nunique()!=2:return {'status':'INSUFFICIENT_DATA'}
 y=(df.diagnosis=='SZ').to_numpy(int)
 x=df[source_col].astype(str).to_numpy()
 if min(np.bincount(y))<5:return {'status':'TOO_FEW_PER_CLASS'}
 p=np.zeros(len(df),float)
 for tr,te in StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(x,y):
  # Laplace smoothing and a training-only fallback; avoids optimistic in-sample mapping.
  trgroups=x[tr];vals=y[tr];pri=(int(vals.sum())+1)/(len(vals)+2)
  rates={g:(int(vals[trgroups==g].sum())+1)/(int((trgroups==g).sum())+2) for g in set(trgroups)}
  p[te]=[rates.get(g,pri) for g in x[te]]
 yh=(p>=.5).astype(int)
 return {'status':'COMPLETE_DESCRIPTIVE_OOF', 'n':int(len(df)), 'n_sz':int(y.sum()),'n_hc':int((y==0).sum()),
         'accuracy':float(accuracy_score(y,yh)),'balanced_accuracy':float(balanced_accuracy_score(y,yh)),
         'auroc':float(roc_auc_score(y,p)),
         'predictor':source_col,'validation':'5fold stratified OOF; source metadata only; not external or confirmatory'}

def cached_values(v5root,ids,out):
 data=[];cache_root=v5root/'PREPARED/ASZED_153'
 for sid in sorted(ids):
  f=cache_root/(sid+'.npz')
  if not f.is_file():
   data.append({'participant_id':sid,'cache_status':'MISSING','cache_path':str(f)})
   continue
  with np.load(f,allow_pickle=False) as z:
   x=np.asarray(z['X'],dtype='float32')
  digest=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
  data.append({'participant_id':sid, 'cache_status':'READ', 'cache_path':str(f),
               'windows':len(x), 'channels':int(x.shape[1]), 'samples_per_window':int(x.shape[2]),
               'full_cached_bag_sha256':digest,'rms_uV_if_standardized':float(np.sqrt(np.mean(x.astype('float64')**2))),
               'min':float(np.min(x)),'max':float(np.max(x)),'all_zero':bool(np.all(x==0)),
               'min_window_std':float(np.std(x,axis=(1,2)).min()),
               'max_window_std':float(np.std(x,axis=(1,2)).max())})
 df=pd.DataFrame(data);df.to_csv(out/'ASZED_DUPLICATE_CACHED_SIGNAL_DIAGNOSTIC.csv',index=False)
 return df

def compare_two_raw(df,subjects,out):
 import mne
 from collections import Counter
 rows=[]
 for sid in subjects[:2]:
  r=df[df.participant_id==sid]
  if len(r)!=1:continue
  file=Path(r.iloc[0].source_filepath)
  if not file.is_file():rows.append({'participant_id':sid,'status':'FILE_UNAVAILABLE'});continue
  raw=mne.io.read_raw_edf(str(file),preload=False,verbose='ERROR')
  fs=int(raw.info['sfreq'])
  cutoff=min(raw.n_times,fs*10)
  # Only same number of channels and sampling frequency permit sample-by-sample checking.
  arr=raw.get_data(start=0,stop=cutoff)
  rows.append({'participant_id':sid,'status':'LOADED','sfreq':fs,'shape':list(arr.shape),
               'ten_sec_original_signal_sha256':hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
               'rms_volts':float(np.sqrt(np.mean(arr**2)))})
 pd.DataFrame(rows).to_csv(out/'ASZED_RAW_EDF_FIRST_10S_CHECK.csv',index=False)
 return rows

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--v5-root',default='')
 ap.add_argument('--v5-zip',default='')
 ap.add_argument('--out',required=True)
 ap.add_argument('--compare-raw-pair',action='store_true')
 a=ap.parse_args()
 root=Path(a.v5_root) if a.v5_root else None
 archive=Path(a.v5_zip) if a.v5_zip else None
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 dup=tab(root,archive,'dups');head=tab(root,archive,'header')
 prep=json.loads(load(root,archive,'prep'));integ=json.loads(load(root,archive,'integrity'))
 required={'first_participant','other_participant','first_window','other_window','window_sha256'}
 if not required.issubset(dup):raise RuntimeError('Unexpected V5 duplicate report format')
 if not {'participant_id','diagnosis','sfreq','source_subset'}.issubset(head):raise RuntimeError('Unexpected header format')
 if head.participant_id.duplicated().any():raise RuntimeError('Duplicate participant IDs in 153-person audit')
 components=groups(zip(dup.first_participant,dup.other_participant))
 all_affected=set(v for g in components for v in g)
 clean=head.loc[~head.participant_id.isin(all_affected)].copy()
 if len(clean)+len(all_affected)!=len(head):raise RuntimeError('Internal group accounting mismatch')
 all_stats={'n_original_participant_ids':len(head),'n_label_HC':int((head.diagnosis=='HC').sum()),'n_label_SZ':int((head.diagnosis=='SZ').sum()),
            'n_exact_reused_windows_reported':len(dup),'n_duplicate_components':len(components),'n_participant_ids_affected':len(all_affected),
            'n_after_excluding_all_affected':len(clean),'n_HC_after_exclusion':int((clean.diagnosis=='HC').sum()),
            'n_SZ_after_exclusion':int((clean.diagnosis=='SZ').sum()),
            'status':'EXCLUDE_ALL_DUPLICATE_COMPONENTS_FOR_ANY_OPTIONAL_EXPLORATORY_CV',
            'scientific_warning':'Exact cross-subject windows were confirmed in V5. Exclusion is only a sensitivity cohort, not restored independent validation; sampling/device confounding remains.'}
 for i,g in enumerate(components,1):
  gdf=head[head.participant_id.isin(g)]
  all_stats[f'duplicate_component_{i}']={'participants':g,'n':len(g),'diagnosis_counts':gdf.diagnosis.value_counts().to_dict(),'sample_rates':gdf.sfreq.value_counts().to_dict()}
 audit={'v5_summary':prep,'v5_integrity':integ,'observed_duplicates':all_stats,'source_metadata_proxy_cv':{
          'full_sampling_frequency':site_predictions(head,'sfreq'),
          'after_exclusion_sampling_frequency':site_predictions(clean,'sfreq'),
          'full_subset':site_predictions(head,'source_subset'),
          'after_exclusion_subset':site_predictions(clean,'source_subset')},
        'recommended_use':'Report V5 as DATASET INTEGRITY FAILURE, not model performance. Do not call V4 (77-person) external or full ASZED. Use R03-R11 core for Phase12 framing.',
        'no_new_training_performed':True}
 clean[['participant_id','diagnosis','sfreq','source_subset']].to_csv(out/'ASZED_NON_DUPLICATED_ID_CANDIDATES_NOT_YET_CLEARED.csv',index=False)
 pd.DataFrame([{'participant_id':s,'component_id':i,'diagnosis':head.loc[head.participant_id==s,'diagnosis'].iloc[0]} for i,g in enumerate(components,1) for s in g]).to_csv(out/'ASZED_DUPLICATE_COMPONENT_PARTICIPANTS.csv',index=False)
 if root and (root/'PREPARED/ASZED_153').is_dir():
  a_cached=cached_values(root,all_affected,out)
  audit['cached_amplitude_check']={'n_read':int((a_cached.cache_status=='READ').sum()),'n_complete_bag_hashes':int(a_cached.full_cached_bag_sha256.nunique()) if 'full_cached_bag_sha256' in a_cached else None,
   'all_zero_across_read':bool(a_cached[a_cached.cache_status=='READ'].all_zero.all()) if (a_cached.cache_status=='READ').any() else None}
  if a.compare_raw_pair and components:
   audit['raw_comparison']=compare_two_raw(head,components[0],out)
 else:
  audit['cached_amplitude_check']='UNAVAILABLE_FROM_METADATA_ONLY_ZIP. Optional: rerun on V5 Drive folder to check 26 full array hashes and signal amplitudes.'
 (out/'R11_V5_DUPLICATE_AND_SITE_AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,default=str),encoding='utf8')
 with zipfile.ZipFile(out/'R11_FINAL_QC_FOR_REVIEW.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.is_file() and p.suffix.lower() in ('.json','.csv'):z.write(p,p.name)
 print('V5 group audit: 153 ->',len(clean),'after excluding',len(all_affected),'IDs; groups:',len(components))
 print('Site-only OOF BAcc full/clean:',round(audit['source_metadata_proxy_cv']['full_sampling_frequency'].get('balanced_accuracy',float('nan')),4),
       round(audit['source_metadata_proxy_cv']['after_exclusion_sampling_frequency'].get('balanced_accuracy',float('nan')),4))
 print('RESULT ZIP:',out/'R11_FINAL_QC_FOR_REVIEW.zip')
 print('No EEG data, model, V4, V5, or R09-R11 files were changed.')

if __name__=='__main__':main()
