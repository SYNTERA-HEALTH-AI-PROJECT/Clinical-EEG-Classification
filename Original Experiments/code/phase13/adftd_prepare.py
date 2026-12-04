"""Independent reconstruction of author-compatible 1-s, non-overlapping ADFTD crops.
Uses PUBLIC preprocessed derivatives; never claims identity with unpublished author-formatted EEG.
Only converts after strict BIDS/group/channel/sampling checks; no further filtering or leakage.
"""
import argparse, json, os, csv, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from adftd_common import CANONICAL,subjects_table,split_audit,find_derivative_set,sha256,BIN_LABEL,TRI_LABEL
from adftd_preflight import run as preflight

DATASET_NAME='miltiadous_deriv_uV_d1.0s_o0.0s'

def segment_windows(data, samples_per_segment):
 """C×T -> list of contiguous C×samples_per_segment float32 crops; tail excluded."""
 a=np.asarray(data)
 if a.ndim!=2:raise ValueError('Expected channels × samples')
 if a.shape[1] % samples_per_segment:raise ValueError('Chunk not aligned to 1s segment boundary')
 return np.asarray(a,dtype=np.float32).reshape(a.shape[0],-1,samples_per_segment).transpose(1,0,2)

def save_subject(raw,picks,subject,output,chunk_seconds,expected_sfreq,allow_resample=False):
 sfreq=float(raw.info['sfreq'])
 if abs(sfreq-expected_sfreq)>1e-5:
  if not allow_resample:raise ValueError(f'{subject}: sfreq={sfreq}, expected {expected_sfreq}. No implicit resampling.')
  raise NotImplementedError('Explicit resampling not implemented. Examine and document source first.')
 ns=int(round(sfreq));assert np.isclose(ns,sfreq)
 nsec=raw.n_times//ns
 out=output/'data';out.mkdir(parents=True,exist_ok=True)
 records=[];n_rejected=0
 for i in range(0,nsec,chunk_seconds):
  n=min(chunk_seconds,nsec-i)
  chunk=raw.get_data(picks=picks,start=i*ns,stop=(i+n)*ns)*1e6 # MNE returns V; written uV
  if chunk.shape!=(19,n*ns):raise ValueError(f'{subject}: unexpected raw shape {chunk.shape}')
  for j,crop in enumerate(segment_windows(chunk,ns)):
   idx=i+j;filename=f'{subject}_seg{idx:06d}.npy'
   if not np.isfinite(crop).all():n_rejected+=1;continue
   tmp=out/(filename+'.partial.npy');np.save(tmp,np.ascontiguousarray(crop,dtype=np.float32))
   os.replace(tmp,out/filename)
   records.append({'crop_file':filename,'original_rec':subject,'start_sample':idx*ns,
                   'duration_seconds':1.0})
 return records,n_rejected,int(raw.n_times-nsec*ns),sfreq

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',required=True,help='Unmodified OpenNeuro ds004504 root')
 ap.add_argument('--out',required=True,help='Parent output folder e.g. D:/MTDNet_INDEPENDENT/data')
 ap.add_argument('--chunk-seconds',type=int,default=30)
 ap.add_argument('--sfreq',type=float,default=500.0)
 ap.add_argument('--source-version',default='S3-current-snapshot-unpinned',help='Report source; S3 is not pinned v1.0.9')
 ap.add_argument('--channel-map',type=Path,help='OPTIONAL JSON map from canonical names to actual names, manually verified')
 ap.add_argument('--binary-only',action='store_true',help='FAST: process only 36 AD + 29 HC; preserve FTD source on disk for later')
 a=ap.parse_args()
 if a.chunk_seconds<1:raise ValueError('chunk-seconds must be positive')
 pre=preflight(a.root)
 if pre['status']!='READY_TO_INSPECT_SIGNAL':raise RuntimeError('Preflight BLOCKED; download/fix dataset first')
 import mne
 df=subjects_table(a.root)
 if a.binary_only: df=df[df.Group.isin(['A','C'])].reset_index(drop=True)
 output=Path(a.out).resolve()/DATASET_NAME
 output.mkdir(parents=True,exist_ok=True)
 channel_map=json.loads(a.channel_map.read_text(encoding='utf8')) if a.channel_map else {x:x for x in CANONICAL}
 if set(channel_map)!=set(CANONICAL) or len(set(channel_map.values()))!=19:raise ValueError('Channel map must cover exactly the 19 unique canonical names')
 manifest=[];records=[]; per_subject=[]
 source_files=pre['signal_files']
 for k,person in enumerate(df.participant_id,1):
  group=df.set_index('participant_id').loc[person,'Group']
  if group not in ('A','C','F'):raise ValueError(f'Invalid group for {person}')
  p=Path(a.root)/source_files[person]
  raw=mne.io.read_raw_eeglab(str(p),preload=False,verbose='ERROR')
  try:
   actual=[channel_map[x] for x in CANONICAL]
   missing=[ch for ch in actual if ch not in raw.ch_names]
   if missing:raise ValueError(f'{person}: missing channels {missing}; available: {raw.ch_names}. Supply an EXPLICIT reviewed --channel-map JSON')
   picks=[raw.ch_names.index(ch) for ch in actual]
   if len(set(picks))!=19:raise AssertionError('Duplicate channels')
   fs=float(raw.info['sfreq']);outrows,rejected,tail,fs=save_subject(raw,picks,person,output,a.chunk_seconds,a.sfreq)
   if not outrows:raise ValueError(f'{person}: no usable 1-s windows')
   for row in outrows:
    row.update({'Group':group,'label_binary':BIN_LABEL.get(group,-1),'label_three_class':TRI_LABEL[group]})
   records.extend(outrows)
   per_subject.append({'subject_id':person,'Group':group,'file':str(p.relative_to(Path(a.root))),
       'file_sha256':sha256(p),'sfreq':fs,'n_channels_read':len(raw.ch_names),'selected_channels':CANONICAL,
       'n_segments':len(outrows),'n_nonfinite_rejected':rejected,'trailing_samples_dropped':tail})
   print(f'[{k}/{len(df)}] {person}: {len(outrows)} segments, {group}',flush=True)
  finally:raw.close()
 # Enforce all subjects present before publishing annotation files.
 if len(per_subject)!=(65 if a.binary_only else 88):raise AssertionError('Incomplete subject set')
 splits=split_audit(df)
 split3=split_audit(subjects_table(a.root),True) if not a.binary_only else []
 splitmap={r['subject_id']:r['split'] for r in splits};splitmap3={r['subject_id']:r['split'] for r in split3}
 for row in records:
  row['split_binary']=splitmap.get(row['original_rec'],'excluded_FTD')
  row['split_three_class']=splitmap3.get(row['original_rec'],'not_generated_binary_only')
 import pandas as pd
 allrows=pd.DataFrame(records)
 binrows=allrows[allrows.Group.isin(['C','A'])][['crop_file','label_binary','original_rec']].rename(columns={'label_binary':'label'})
 trirows=allrows[['crop_file','label_three_class','original_rec']].rename(columns={'label_three_class':'label'})
 assert binrows.original_rec.nunique()==65 and (a.binary_only or trirows.original_rec.nunique()==88)
 assert binrows.groupby('original_rec').label.nunique().max()==1
 assert trirows.groupby('original_rec').label.nunique().max()==1
 binrows.to_csv(output/'annot_all_hc-ad.csv',index=False)
 if not a.binary_only:trirows.to_csv(output/'annot_all_hc-ftd-ad.csv',index=False)
 allrows.to_csv(output/'phase15_crop_manifest.csv',index=False)
 pd.DataFrame(splits).to_csv(output/'phase15_author_binary_subject_split.csv',index=False)
 if not a.binary_only:pd.DataFrame(split3).to_csv(output/'phase15_author_threeclass_subject_split.csv',index=False)
 pd.DataFrame(per_subject).to_csv(output/'phase15_subject_preprocessing.csv',index=False)
 report={'status':'COMPLETE_INDEPENDENT_RECONSTRUCTION_NOT_EXACT_AUTHOR_DATA','source':'OpenNeuro ds004504 public derivatives','source_version_claim':a.source_version,
         'raw_root':str(Path(a.root).resolve()),'out':str(output),'participants_sha256':sha256(Path(a.root)/'participants.tsv'),
         'source_eeg_files_verified':len(df),'group_counts':dict(Counter(row['Group'] for row in per_subject)),
         'binary_counts':dict(Counter(row['split_binary'] for row in records if row['Group'] in ('A','C'))),
         'n_subjects_binary':65,'n_subjects_threeclass':(None if a.binary_only else 88),'n_windows_binary':len(binrows),'n_windows_threeclass':(None if a.binary_only else len(trirows)),
         'n_nonfinite_rejected':sum(x['n_nonfinite_rejected'] for x in per_subject),'input_units':'MNE volts converted to microvolts (*1e6)',
         'canonical_channels':CANONICAL,'window_length_seconds':1.0,'hop_seconds':1.0,'sfreq_required':a.sfreq,
         'binary_only':a.binary_only,'dataset_variant':'Public derivatives, existing dataset denoising; no additional filtering or ICA/ASR applied by this script',
         'limitations':['Author original crop payload unavailable; not bit-identical reproduction','S3 current snapshot version not guaranteed if source_version is unpinned',
                        'Author code prints test metrics each epoch and uses last checkpoint in final evaluation; avoid claiming sealed-test confirmation from that script']}
 (output/'phase15_provenance.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 print('COMPLETE:',output,'\n',json.dumps({k:v for k,v in report.items() if k not in ('limitations','canonical_channels')},indent=2))
if __name__=='__main__':main()
