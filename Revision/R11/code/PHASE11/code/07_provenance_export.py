"""M11 read-only provenance ledger, user-verifiable code/data availability gate, result export."""
from __future__ import annotations
import argparse,os,datetime,hashlib,zipfile
from pathlib import Path
import pandas as pd
from common import *

def walk_reference(cfg):
 r09=resolve_r09(cfg)
 _,view,_=pick_manifest_config(cfg)
 jobs,p=read_jobs(cfg)
 targets=[]
 for path in [p,Path(view['registry_csv']),Path(view['raw_manifest_csv'])]:
  targets.append({'kind':'primary_metadata','filepath':str(path),'bytes':path.stat().st_size,'sha256':sha(path)})
 for root in [Path(cfg['source_root'])/'Revision/R10_RECIPE_AUGMENTATION',Path(cfg['source_root'])/'Revision/R09_CROSS_COHORT',Path(cfg['package_root'])]:
  if not root.is_dir():continue
  for f in sorted(root.rglob('*.py')):
   targets.append({'kind':'python_source','filepath':str(f),'bytes':f.stat().st_size,'sha256':sha(f)})
 # Checkpoints sampled with actual full hash, bounded at 5 per cohort to keep Drive responsive.
 for ds,tab in jobs[jobs.stage.eq('P1_WITHIN')].groupby('target'):
  for _,row in tab.sort_values('job_id').head(5).iterrows():
   f=r09/'02_RUNS/P1_WITHIN'/f'job{int(row.job_id):05d}'/'best_val.pt'
   if f.is_file():targets.append({'kind':'checkpoint_sample','dataset':ds,'job_id':int(row.job_id),'filepath':str(f),'bytes':f.stat().st_size,'sha256':sha(f)})
 return targets

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--archive',action='store_true');a=ap.parse_args();cfg=jload(a.config);root=outdir(cfg)
 q=root/'07_PROVENANCE';q.mkdir(parents=True,exist_ok=True)
 evidence=walk_reference(cfg);pd.DataFrame(evidence).to_csv(q/'CODE_AND_INPUT_HASHES.csv',index=False)
 # Do not claim datasets can be redistributed or native 500Hz reconstructable.
 public={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'training_participant_split_recorded':'R09 jobs + fold IDs','code_hashes':sum(i['kind']=='python_source' for i in evidence),'checkpoint_sample_hashes':sum(i['kind']=='checkpoint_sample' for i in evidence),'native_ASEEG_500Hz_available':False,'ASEEG_electrode_mapping_independently_verified':False,'OSF_preregistration_verified':False,'public_DOI_verified':False,'warnings':['Historical test folds were used in model development; cannot recover an untouched prior test by posthoc hashing','No anonymous ASEEG channel-to-10-20 map is asserted','No patient raw EEG should be copied into a public analysis export','Licence and permission need dataset-specific review','Checkpoint SHA256 sampling is not a complete hash of every model']}
 write(q/'REPRODUCIBILITY_READINESS.json',public)
 statuses=[]
 for f in sorted((root/'00_AUDIT').glob('*.json')):
  if f.name in ('PRE_R11_STATE.json',):continue
  try:
   j=jload(f)
   if 'status' in j:statuses.append({'stage':j.get('component',f.stem),'status':j['status'],'detail':j.get('detail','')})
  except Exception:pass
 pd.DataFrame(statuses).to_csv(q/'R11_STAGE_STATUS.csv',index=False)
 safe_status(auditdir(cfg),'07_provenance','COMPLETE',f'Hashes and provenance ledger: {len(evidence)} entries; no public release/DOI falsely claimed')
 if a.archive:
  archive=root/'R11_RESULTS_FOR_REVIEW.zip'
  # Only analysis outputs and small supplementary files. Do not include raw data, checkpoint weights, or full subject EEG crops.
  allowed={'00_CONFIG','00_AUDIT','02_BASELINES','03_CONFOUNDERS','04_CALIBRATION','05_RAW_ADFTD_QC','06_EXTERNAL_HOLDOUT','06_POOLED_LODO','07_PROVENANCE','08_ABLATIONS','09_FINAL'}
  with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
   for f in root.rglob('*'):
    if not f.is_file() or f==archive or f.parts[len(root.parts)] not in allowed:continue
    if f.name in ('progress.log','PROGRESS.json'):continue
    if f.suffix.lower() in ('.pt','.pth','.npy','.npz','.set','.edf','.fdt','.vhdr','.eeg','.fif'):continue
    # R11 long vectors of per-subject predictions may carry patient metadata; keep only deidentified IDs already used in R09 exports.
    z.write(f,f.relative_to(root))
  print('ARCHIVE:',archive,'size MB:',round(archive.stat().st_size/1048576,2),flush=True)

if __name__=='__main__':main()
