"""Optional M7 raw ADFTD 500-Hz QC threshold audit, not a train-by-test factorial.
 No interpolation from derived 128-Hz recordings. Strict original-data provenance.
"""
from __future__ import annotations
import argparse,re
from pathlib import Path
import numpy as np
import pandas as pd
from common import *

def read_raw(path):
 import mne
 suf=path.suffix.lower()
 if suf=='.set':return mne.io.read_raw_eeglab(str(path),preload=False,verbose='ERROR')
 if suf=='.edf':return mne.io.read_raw_edf(str(path),preload=False,verbose='ERROR')
 if suf=='.vhdr':return mne.io.read_raw_brainvision(str(path),preload=False,verbose='ERROR')
 raise ValueError(f'Unsupported raw signal: {path}')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--raw-bids-root',default='');ap.add_argument('--max-recordings',type=int,default=0);a=ap.parse_args();cfg=jload(a.config)
 root=Path(a.raw_bids_root or cfg.get('adftd_raw_bids_root') or '')
 out=outdir(cfg)/'05_RAW_ADFTD_QC';out.mkdir(parents=True,exist_ok=True)
 if not str(root) or str(root)=='.' or not root.is_dir():
  safe_status(auditdir(cfg),'04_adftd_raw_qc','BLOCKED_DATA_REQUIRED','ADFTD native raw BIDS root unavailable; cannot infer 500-Hz raw from derived crops')
  (out/'REQUIRED_RAW_PATH.txt').write_text('Set adftd_raw_bids_root in R11_CONFIG.json to the original OpenNeuro ds004504/raw BIDS directory. Original .set/.edf/.vhdr required.\n')
  return
 files=[p for p in root.rglob('*') if p.suffix.lower() in ('.set','.edf','.vhdr') and 'derivatives' not in [x.lower() for x in p.parts] and 'sourcedata' not in [x.lower() for x in p.parts]]
 files.sort()
 if a.max_recordings>0:files=files[:a.max_recordings]
 if not files:
  safe_status(auditdir(cfg),'04_adftd_raw_qc','BLOCKED_DATA_REQUIRED',f'No raw EEG files under {root}')
  return
 thresholds=[(250,125),(250,150),(300,125),(300,150),(350,175)]
 data=[];err=[]
 for ni,p in enumerate(files,1):
  try:
   raw=read_raw(p);sf=float(raw.info['sfreq'])
   if sf<490 or sf>510:
    raise RuntimeError(f'Raw acquisition sfreq={sf} Hz (not 500): separate validation required')
   nchan=len(raw.ch_names);samples=raw.n_times
   starts=np.arange(0,samples-int(round(sf))+1,int(round(sf)))
   passed={x:0 for x in thresholds};tested=0
   # Read one second at a time to limit peak RAM for large recordings.
   for j,start in enumerate(starts):
    x=raw.get_data(start=int(start),stop=int(start)+int(round(sf)))
    x=np.asarray(x,dtype=float)*1e6
    if not np.isfinite(x).all():continue
    ptp=np.max(np.ptp(x,axis=1));jump=np.max(np.abs(np.diff(x,axis=1)))
    for pair in thresholds:
     if ptp<=pair[0] and jump<=pair[1]:passed[pair]+=1
    tested+=1
   match=re.search(r'(sub-[A-Za-z0-9]+)',str(p))
   sid=match.group(1) if match else 'UNVERIFIED_ID_'+str(ni)
   for ptp,jump in thresholds:data.append({'subject_id':sid,'recording':str(p),'raw_sfreq':sf,'channels':nchan,'total_tested_1s_windows':tested,'ptp_uv':ptp,'jump_uv':jump,'strict_retained':passed[(ptp,jump)],'strict_fraction':passed[(ptp,jump)]/tested if tested else None,'annotation':'DESCRIPTIVE_ONLY_NO_MODEL_RETRAIN'})
   print(f'[RAW QC] {ni}/{len(files)} {p.name} windows={tested}',flush=True)
  except Exception as e:err.append({'source_file':str(p),'error':repr(e)})
 pd.DataFrame(data).to_csv(out/'ADFTD_raw_threshold_retention.csv',index=False)
 pd.DataFrame(err,columns=['source_file','error']).to_csv(out/'raw_read_errors.csv',index=False)
 safe_status(auditdir(cfg),'04_adftd_raw_qc','COMPLETE' if not err else 'PARTIAL',f'{len(files)} raw source recordings scanned; {len(err)} failures; threshold retention only, not a QC performance factorial')

if __name__=='__main__':main()
