"""R09 cross-cohort EEG audit. Fail closed on subject identity and channel provenance."""
from __future__ import annotations
import hashlib, json, time, os, sys, math, random, subprocess, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

CHANNEL_ALIASES={'T3':'T7','T4':'T8','T5':'P7','T6':'P8'}
FAMILIES={'SZ':{'HC':0,'SZ':1},'AD':{'HC':0,'AD':1}}
REGISTRY_COLUMNS=['dataset_id','disease_family','independence_group','active','channel_verified','recording_state','expected_channels','notes']
MANIFEST_COLUMNS=['dataset_id','participant_id','diagnosis','sex','site','filepath','sfreq','channels','unit','input_layout','source_identifier']

def load_cfg(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
def hseed(*s):return int(hashlib.sha256('|'.join(map(str,s)).encode()).hexdigest()[:8],16)
def timestamp():return pd.Timestamp.utcnow().isoformat()
def write_json(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=str));t.replace(p)
def log(folder,msg,**progress):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 m=f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
 print(m,flush=True)
 with (folder/'progress.log').open('a',encoding='utf-8') as f:f.write(m+'\n')
 p=folder/'PROGRESS.json';d={}
 if p.exists():
  try:d=json.loads(p.read_text())
  except (ValueError,OSError):pass
 d.update(progress);d['last_update_utc']=timestamp();write_json(p,d)

def boolflag(x):
 if isinstance(x,(bool,np.bool_)):return bool(x)
 return str(x).strip().lower() in ('1','true','yes','y')
def normchan(s):
 z=str(s).strip().replace('EEG ','').split('-')[0].strip()
 if not z:return ''
 canonical=['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']
 aliases={'t3':'T7','t4':'T8','t5':'P7','t6':'P8'}
 lookup={x.lower():x for x in canonical}
 return aliases.get(z.lower(),lookup.get(z.lower(),z))
def parse_channels(text):
 if pd.isna(text) or not str(text).strip():return []
 return [normchan(x) for x in str(text).split(',')]

def read_registry(cfg):
 p=Path(cfg['registry_csv']);df=pd.read_csv(p).fillna('')
 missing=set(REGISTRY_COLUMNS)-set(df)
 if missing:raise ValueError(f'{p} missing columns: {missing}')
 df['dataset_id']=df.dataset_id.astype(str)
 if df.dataset_id.duplicated().any():raise ValueError('Duplicate dataset IDs in registry')
 for c in ('active','channel_verified'):df[c]=df[c].map(boolflag)
 df['expected_channels']=pd.to_numeric(df.expected_channels,errors='raise').astype(int)
 df=df[df.active].copy()
 return df

def read_manifest(cfg,active_only=True):
 p=Path(cfg['raw_manifest_csv']);m=pd.read_csv(p,dtype=str).fillna('')
 missing=set(MANIFEST_COLUMNS)-set(m)
 if missing:raise ValueError(f'{p} missing columns: {missing}')
 if active_only:
  allowed=set(read_registry(cfg).dataset_id);m=m[m.dataset_id.isin(allowed)].copy()
 if len(m)==0:raise ValueError('No active participants. Enable cohort(s) in datasets_registry.csv and import valid records.')
 for c in ['dataset_id','participant_id','diagnosis','filepath','site']:
  if (m[c].str.strip()=='').any():raise ValueError(f'Manifest has empty {c}')
 if m[['dataset_id','participant_id','filepath']].duplicated().any():raise ValueError('Duplicate data reference in manifest')
 shared=m.groupby('filepath').dataset_id.nunique()
 if (shared>1).any():raise RuntimeError('Identical source file path registered under multiple cohorts; cannot claim external independence')
 reg=read_registry(cfg).set_index('dataset_id')
 if not set(m.dataset_id).issubset(set(reg.index)):raise ValueError('Manifest has dataset not in registry')
 for ds,d in m.groupby('dataset_id'):
  fam=reg.loc[ds,'disease_family']
  if fam not in FAMILIES:raise ValueError('Unsupported disease_family: '+str(fam))
  if not set(d.diagnosis).issubset(FAMILIES[fam]):raise ValueError(f'{ds}: expected labels {list(FAMILIES[fam])}; found {sorted(d.diagnosis.unique())}')
  if not d.groupby('participant_id').diagnosis.nunique().eq(1).all():raise ValueError(f'Conflicting labels in {ds}')
  if not d.groupby('participant_id').site.nunique().eq(1).all():raise ValueError(f'Conflicting site in {ds}')
  if not d.groupby('participant_id').sex.nunique().eq(1).all():raise ValueError(f'Conflicting sex in {ds}')
  ids=d.drop_duplicates('participant_id')
  if ids.diagnosis.nunique()!=2:raise ValueError(f'{ds}: need HC and disease class; found {ids.diagnosis.unique().tolist()}')
 return m

def participants(cfg):
 m=read_manifest(cfg)
 return m.drop_duplicates(['dataset_id','participant_id'])[['dataset_id','participant_id','diagnosis','sex','site']].copy()

def check_independence(cfg,ds_source,ds_target):
 r=read_registry(cfg).set_index('dataset_id')
 a=r.loc[ds_source];b=r.loc[ds_target]
 if str(a.disease_family)!=str(b.disease_family):raise ValueError('Cross-disease transfer is not defined (SZ and AD labels differ)')
 if cfg.get('require_distinct_independence_group_for_cross_cohort',True) and a.independence_group==b.independence_group:
  raise RuntimeError(f'{ds_source} and {ds_target} share independence_group={a.independence_group}; not external cohorts')
 if cfg.get('require_verified_channels_for_cross_cohort',True) and (not bool(a.channel_verified) or not bool(b.channel_verified)):
  raise RuntimeError(f'Unverified electrode mapping: {ds_source} or {ds_target}; cannot claim cross-cohort transfer')

def channel_set(cfg,family,ds_names):
 # Fail with the dataset name, rather than an opaque pandas iloc[0] IndexError.
 m=read_manifest(cfg)
 for ds in ds_names:
  if not (m.dataset_id==ds).any():
   raise ValueError(f'{ds}: no participant rows in manifest. Dataset is active but was not imported. Run import or deactivate it.')
 r=read_registry(cfg).set_index('dataset_id');p=cfg['harmonize']['channel_sets']
 if family=='SZ':names=list(p['SZ_16'])
 else:names=list(p['Dementia_19'])
 if len(ds_names)==1:
  # Anonymous ASEEG channels can be used for within-cohort validation ONLY.
  ds=ds_names[0]
  if not bool(r.loc[ds,'channel_verified']):
   names=parse_channels(read_manifest(cfg).query('dataset_id==@ds').iloc[0].channels)
  else:
   n=int(r.loc[ds,'expected_channels'])
   if family=='SZ' and n==19:names=list(p['Dementia_19'])
 m=read_manifest(cfg)
 for ds in ds_names:
  rows=m[m.dataset_id==ds]
  observed=set(parse_channels(rows.iloc[0].channels))
  if not set(names).issubset(observed):
   raise RuntimeError(f'Missing channels in {ds}: {sorted(set(names)-observed)}. Do not invent indices or pad missing channels.')
  for txt in rows.channels.drop_duplicates():
   channels=parse_channels(txt)
   if len(channels)!=len(set(channels)) or not set(names).issubset(channels):raise ValueError(f'Inconsistent channel map {ds}: {txt}')
 return names

def load_signal(row):
 """Read one record, no inferred channel order. Output C×T, sfreq, input kind."""
 p=Path(row.filepath);layout=str(row.input_layout).strip();fmt=p.suffix.lower()
 if not p.is_file():raise FileNotFoundError(p)
 if layout in ('mne_edf','mne_fif','mne_set'):
  import mne
  if layout=='mne_edf':raw=mne.io.read_raw_edf(str(p),preload=True,verbose='ERROR')
  elif layout=='mne_fif':raw=mne.io.read_raw_fif(str(p),preload=True,verbose='ERROR')
  else:raw=mne.io.read_raw_eeglab(str(p),preload=True,verbose='ERROR')
  actual=[normchan(s) for s in raw.ch_names]
  wanted=parse_channels(row.channels)
  if any(c not in actual for c in wanted):raise ValueError(f'Missing channel in EEG header of {p}: {set(wanted)-set(actual)}')
  x=np.asarray(raw.get_data(picks=[actual.index(c) for c in wanted]),np.float32)
  sfreq=float(raw.info['sfreq'])
  # MNE get_data() is volts. Conversion to microvolts is explicit.
  return x*1e6,sfreq,'continuous',wanted
 if fmt=='.npz':
  with np.load(p,allow_pickle=False) as f:
   if 'X' in f:x=np.asarray(f['X'],dtype=np.float32)
   elif 'data' in f:x=np.asarray(f['data'],dtype=np.float32)
   else:raise ValueError(f'{p}: expected X or data field')
 elif fmt=='.npy':x=np.asarray(np.load(p,allow_pickle=False),dtype=np.float32)
 elif fmt in ('.eea','.txt','.csv','.asc') or (not fmt and layout in ('channel_by_sample_txt','flat_channels_concat')):
  if layout not in ('channel_by_sample_txt','flat_channels_concat'):
   raise ValueError(f'{p}: TXT/CSV requires an explicitly verified input_layout')
  x=np.loadtxt(p,delimiter=',' if fmt=='.csv' else None).astype(np.float32)
  nc=len(parse_channels(row.channels))
  if layout=='flat_channels_concat':
   # Moscow TXT: file is a flat vector of consecutive complete electrode traces.
   # Only valid when layout, order and physical units were established externally.
   if x.ndim!=1 or x.size%nc:
    raise ValueError(f'{p}: expected one flattened numeric vector divisible into {nc} channel blocks; got {x.shape}')
   x=x.reshape(nc,-1)
  elif x.ndim!=2 or x.shape[0]!=nc:
   raise ValueError(f'{p}: channel_by_sample_txt must have shape [{nc}, T]; got {x.shape}')
 else:raise ValueError(f'Unsupported signal file {p}; supported: EDF/FIF/SET/NPY/NPZ/EEA/TXT/CSV ASCII')
 if x.ndim==3:
  if layout!='window_bank_NCT':raise ValueError(f'{p}: 3D signals need input_layout=window_bank_NCT')
  kind='windows'
 elif x.ndim==2:
  if layout not in ('continuous_CT','channel_by_sample_txt','single_crop_CT','flat_channels_concat'):
   raise ValueError(f'{p}: 2D signal requires continuous_CT, single_crop_CT or channel_by_sample_txt')
  kind='continuous'
 else:raise ValueError(f'{p}: expected 2D or 3D signal, got {x.shape}')
 unit=str(row.unit).strip().lower().replace('µ','u').replace('μ','u')
 if unit in ('v','volt','volts'):x=x*1e6
 elif unit not in ('uv','microvolt','microvolts'):raise ValueError(f'{p}: must explicitly set unit V or uV')
 sfreq=float(row.sfreq)
 if not 1<=sfreq<=2000:raise ValueError(f'{p}: invalid sampling rate {sfreq}')
 if not np.isfinite(x).all():raise ValueError(f'{p}: NaN/inf samples')
 channels=parse_channels(row.channels)
 if x.shape[-2]!=len(channels):raise ValueError(f'{p}: {x.shape[-2]} channels != {len(channels)} manifest')
 return x,sfreq,kind,channels

def signal_windows(x,sfreq,kind,source_ch,wanted_ch,target_fs=128):
 from scipy.signal import resample_poly
 from fractions import Fraction
 chix=[source_ch.index(x) for x in wanted_ch]
 if kind=='continuous':x=x[chix];chunks=[x]
 else:chunks=[xx[chix] for xx in x]
 ratio=Fraction(int(target_fs),1)/Fraction(str(float(sfreq)))
 ratio=ratio.limit_denominator(4096)
 out=[]
 for xx in chunks:
  yy=resample_poly(xx,ratio.numerator,ratio.denominator,axis=-1).astype(np.float32)
  n=yy.shape[-1]//target_fs
  if n:
   a=yy[:,:n*target_fs].reshape(len(wanted_ch),n,target_fs).transpose(1,0,2)
   out.append(a)
 if not out:return np.empty((0,len(wanted_ch),target_fs),np.float32)
 return np.concatenate(out)

def cache_path(cfg,dataset,sid,channel_id):
 # Write cache only to output_root (ASEEG2). Never write into older ASEEG input caches.
 return Path(cfg['output_root'])/'00_HARMONIZED'/dataset/channel_id/'subjects'/(sid+'.npz')

def existing_cache_path(cfg,dataset,sid,channel_id):
 paths=[cache_path(cfg,dataset,sid,channel_id)]
 paths += [Path(root)/dataset/channel_id/'subjects'/(sid+'.npz') for root in cfg.get('cache_input_roots',[])]
 for p in paths:
  if p.is_file() and p.with_suffix('.done.json').is_file():
   return p
 return None

def load_bag(cfg,ds,sid,channels):
 channel_id='C'+str(len(channels))+'_'+hashlib.sha256(','.join(channels).encode()).hexdigest()[:10]
 p=existing_cache_path(cfg,ds,sid,channel_id)
 if p is None:raise FileNotFoundError(f'Harmonized cache missing for {ds}/{sid} channel_set={channel_id}. Run 00_prepare_all.py before training')
 with np.load(p,allow_pickle=False) as f:x=np.asarray(f['X'],np.float32); saved=list(f['channels'].astype(str))
 if list(saved)!=list(channels) or x.ndim!=3 or x.shape[1:]!=(len(channels),128):raise RuntimeError('Harmonized cache metadata mismatch: '+str(p))
 return x

def load_repo_model(cfg,in_channels=19,out_classes=2,device='cpu'):
 import torch
 repo=Path(cfg['official_repo']);p=repo/'src'/'model.py'
 if not p.is_file():raise FileNotFoundError(f'Missing official MTDNet source {p}; use 01_preflight --setup-repo')
 sys.path.insert(0,str(p.parent))
 from model import RNN_EEG
 c=cfg['training']
 model=RNN_EEG(in_nch=in_channels,first_layer_ch=int(c['first_layer_ch']),lstm_nch=int(c['lstm_nch']),post_lin_weights=list(c['post_lin_weights']),out_nch=out_classes).to(device)
 return model

def seed_all(seed):
 import torch
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def make_outer_split(p,rep,folds=5):
 from sklearn.model_selection import StratifiedKFold
 p=p.sort_values('participant_id').reset_index(drop=True)
 if p.participant_id.duplicated().any():raise ValueError('Duplicate subjects in outer split')
 y=p.diagnosis.astype(str)
 # Joint diagnosis x sex only if enough participants in every subgroup.
 joint=y+'|'+p.sex.fillna('').astype(str)
 strata=joint if joint.value_counts().min()>=folds else y
 if strata.value_counts().min()<folds:raise RuntimeError('At least 5 participants per stratification class required for five-fold CV')
 s=StratifiedKFold(n_splits=folds,shuffle=True,random_state=110_000+int(rep))
 return [(p.iloc[tr].participant_id.tolist(),p.iloc[te].participant_id.tolist()) for tr,te in s.split(p,strata)]

def split_train_val(participants,ids,seed):
 from sklearn.model_selection import train_test_split
 p=participants.set_index('participant_id').loc[ids].reset_index()
 frac=0.2
 y=p.diagnosis.astype(str)
 if y.value_counts().min()<2:raise RuntimeError('Insufficient participants per class for validation')
 joint=y+'|'+p.sex.astype(str)
 strat=joint if joint.value_counts().min()>=2 else y
 tr,va=train_test_split(p.participant_id.to_numpy(),test_size=frac,random_state=int(seed),stratify=strat)
 return list(tr),list(va)

def group_metrics(df):
 from sklearn.metrics import balanced_accuracy_score,accuracy_score,roc_auc_score,f1_score,brier_score_loss,log_loss,confusion_matrix
 out={'n':int(len(df)),'n_sites':int(df.dataset_id.nunique())}
 if df.empty:return out
 y=df.y_true.astype(int).to_numpy();q=df.p1.to_numpy(float); pred=(q>=.5).astype(int)
 out.update({'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',labels=[0,1],zero_division=0)),'brier':float(brier_score_loss(y,q)),'log_loss':float(log_loss(y,np.stack([1-q,q],axis=1),labels=[0,1])),'confusion':confusion_matrix(y,pred,labels=[0,1]).tolist()})
 out['auroc']=float(roc_auc_score(y,q)) if len(set(y))==2 else None
 return out

def ci_bootstrap(df,metric,n=2000,seed=42):
 if df.empty:return [None,None]
 ids=np.arange(len(df));rng=np.random.default_rng(seed);values=[]
 for i in range(n):
  sample=df.iloc[rng.choice(ids,size=len(ids),replace=True)]
  if sample.y_true.nunique()<2:continue  # bootstrap draw with one class cannot define BAcc/AUROC
  v=group_metrics(sample).get(metric)
  if v is not None and np.isfinite(v):values.append(v)
 if not values:return [None,None]
 return [float(np.quantile(values,.025)),float(np.quantile(values,.975))]
