"""R11 common facilities: never mutate R09/R10; no invented evidence."""
from __future__ import annotations
import hashlib, json, os, csv, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from r09_core import read_registry,read_manifest,read_registry as _rr, write_json

DRIVE=Path('/content/drive')
SOURCE=DRIVE/'MyDrive'/'ASEEG'
ASEEG2=DRIVE/'.shortcut-targets-by-id'/'1KxPf76AequWGEd2x_j1_C228irT5QNwR'/'ASEEG2'
DEFAULT_R09=ASEEG2/'Revision/CLINICAL_EEG_REVISION_RESULTS/R09_CROSS_COHORT'
DEFAULT_R11=ASEEG2/'Revision/CLINICAL_EEG_REVISION_RESULTS/R11_REVIEW_CLOSURE'

def jload(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def write(p,obj):write_json(p,obj)
def read_csv(p):return pd.read_csv(p,dtype=str).fillna('')
def outdir(cfg):return Path(cfg['r11_output_root'])
def auditdir(cfg):return outdir(cfg)/'00_AUDIT'
def asbool(z):return str(z).strip().lower() in ('1','true','yes','y')
def resolve_r09(user_cfg):
 r=Path(user_cfg.get('r09_output_root',DEFAULT_R09))
 if not r.is_dir():raise FileNotFoundError(f'R09 folder absent: {r}')
 return r

def pick_manifest_config(cfg):
 """Require same R09 participant IDs and class labels; no silent switching to a stale manifest.
 R11-only validated override is supported to recover the missing Moscow registry rows;
 no original R09 metadata or predictions are edited.
 """
 root=resolve_r09(cfg)
 override=cfg.get('r09_config_override','')
 if override:
  op=Path(override)
  if not op.is_file():raise FileNotFoundError('R11-only R09 config override absent: '+str(op))
  rcfg=jload(op)
  for key in ['registry_csv','raw_manifest_csv','training','harmonize','official_repo','official_commit']:
   if key not in rcfg:raise RuntimeError('R11 override missing '+key)
  regfile=Path(rcfg['registry_csv']);manfile=Path(rcfg['raw_manifest_csv'])
  if not regfile.is_file() or not manfile.is_file():raise RuntimeError('R11 override registry/manifest missing')
  # Prevent read/write use of an unverified arbitrary config override.
  if (outdir(cfg)/'00_RECOVERY/MOSCOW_METADATA_CHECK.json').is_file():
   marker=jload(outdir(cfg)/'00_RECOVERY/MOSCOW_METADATA_CHECK.json')
   if marker.get('status')!='PASS' or marker.get('registry_sha256')!=sha(regfile) or marker.get('manifest_sha256')!=sha(manfile):
    raise RuntimeError('R11 Moscow metadata recovery marker/hash mismatch')
  else:
   raise RuntimeError('R11 override requires validated Moscow recovery marker')
  r=read_registry(rcfg);m=read_manifest(rcfg);p=m.drop_duplicates(['dataset_id','participant_id'])
  counts=p.groupby('dataset_id').participant_id.nunique().to_dict()
  expect={'ASEEG_EC':101,'ASEEG_EO':97,'ADFTD_BINARY':65,'WARSAW_SZ':28,'MOSCOW_SZ':84}
  for ds,num in expect.items():
   if counts.get(ds)!=num:raise RuntimeError(f'R11 override {ds} expected {num}, found {counts.get(ds)}')
  copy=dict(rcfg);copy['output_root']=str(root)
  roots=[str(root/'00_HARMONIZED')]+list(copy.get('cache_input_roots',[]))
  copy['cache_input_roots']=list(dict.fromkeys(roots))
  return op,copy,counts
 configs=[]
 for p in [root/'00_CONFIG/R09_CONFIG_SOURCE_ASEEG_OUTPUT_ASEEG2.json',root/'00_CONFIG/R09_CONFIG_INTEGRATED.json',root/'00_CONFIG/R09_CONFIG.json']+sorted((root/'00_CONFIG').glob('*.json')):
  if p not in configs and p.is_file():configs.append(p)
 sourcecfg=cfg.get('r09_config_override')
 if sourcecfg:
  p=Path(sourcecfg)
  if not p.is_file():raise FileNotFoundError(p)
  configs.insert(0,p)
 paths=[root/'00_MANIFESTS',root]
 manifest_choices=[]
 for p in paths:
  reg=p/'datasets_registry.csv'; man=p/'participants_manifest.csv'
  if reg.is_file() and man.is_file():manifest_choices.append((reg,man))
 if not manifest_choices:raise FileNotFoundError(f'R09 registry/manifest not found in {paths}; do not create placeholders')
 candidates=[]
 for p in configs:
  try:
   c=jload(p)
   if not all(k in c for k in ('training','harmonize','official_repo','official_commit')):continue
   for reg,man in manifest_choices:
    trial=dict(c,registry_csv=str(reg),raw_manifest_csv=str(man),output_root=str(root))
    r=read_registry(trial); m=read_manifest(trial)
    pp=m.drop_duplicates(['dataset_id','participant_id'])
    counts=pp.groupby('dataset_id').participant_id.nunique().to_dict()
    if counts.get('ADFTD_BINARY')!=65 or counts.get('ASEEG_EC')!=101 or counts.get('ASEEG_EO')!=97:continue
    score=(counts.get('MOSCOW_SZ',0)>=84)*4+(counts.get('WARSAW_SZ',0)>=28)*2+(reg.parent.name=='00_MANIFESTS')*1
    candidates.append((score,p,trial,counts))
  except Exception:continue
 if not candidates:raise RuntimeError('No verified R09 config+manifest candidates with 65/101/97 subjects and known diagnosis. Resolve manually, never guess.')
 candidates.sort(key=lambda x:x[0],reverse=True)
 _,source,trial,counts=candidates[0]
 # Use R09 data sources as READ ONLY; ensure cache path has R09 cached bags.
 cache=str(root/'00_HARMONIZED')
 trial['cache_input_roots']=[cache]+[x for x in trial.get('cache_input_roots',[]) if str(x)!=cache]
 return source,trial,counts

def read_jobs(cfg):
 root=resolve_r09(cfg); p=root/'01_JOBS/R09_ASSIGNMENTS.csv'
 candidates=[p, Path(cfg['package_root'])/'reference/R09_ASSIGNMENTS_VERIFIED_907.csv']
 for path in candidates:
  if not path.exists():continue
  df=pd.read_csv(path).fillna('')
  if not {'job_id','stage','target','sources','channels','seed','repeat','fold'}.issubset(df.columns):continue
  if df.job_id.duplicated().any():raise ValueError('Duplicated job IDs in '+str(path))
  if len(df)<900:continue
  if df.loc[df.stage.eq('P1_WITHIN')].shape[0]!=900:continue
  # Guard against wrong source assignment using actual saved R09 metadata.
  for i in [1,151,301,451,601,751,900]:
   row=df.loc[df.job_id.eq(i)]
   if row.empty:continue
   f=root/'02_RUNS'/str(row.iloc[0].stage)/f'job{i:05d}'/'run_metrics.json'
   if f.is_file():
    old=jload(f);now=row.iloc[0]
    for key in ('target','sources','family'):
     if str(old.get(key))!=str(now[key]):raise RuntimeError(f'R09 job assignment conflict job {i}, {key}. Correct jobs CSV required.')
  return df,path
 raise FileNotFoundError('The 907-row corrected R09 job assignments are missing or invalid.')

def safe_status(root,key,status,detail,**additional):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 write(root/(key+'.json'),{'component':key,'status':status,'detail':detail,**additional})
 print(f'[R11/{key}] {status}: {detail}',flush=True)
