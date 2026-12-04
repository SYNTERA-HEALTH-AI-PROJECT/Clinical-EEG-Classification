"""R11 ASZED same-device 200-Hz integrity-safe exploratory participant CV.

Input data: read-only existing R11 V5 caches (19x128 uV) and attached V5/QC evidence.
No raw EEG extraction, no label guessing, no copy of source EEG.
Training is WITHIN-COHORT only, not untouched external validation.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, io, json, os, sys, traceback, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

HERE=Path(__file__).resolve().parent; PKG=HERE.parent
REFERENCE=PKG/'reference'
DEFAULT_BASE='/content/drive/.shortcut-targets-by-id/1KxPf76AequWGEd2x_j1_C228irT5QNwR/ASEEG2/Revision/CLINICAL_EEG_REVISION_RESULTS'


def jread(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def jwrite(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 temp=p.with_suffix(p.suffix+'.partial')
 temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
 os.replace(temp,p)
def sha_file(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(2<<20),b''):h.update(chunk)
 return h.hexdigest()

def sha_array(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def load_cfg(path):
 cfg=jread(path)
 for n in ('v5_root','output_root'):
  if not cfg.get(n):raise ValueError(f'Missing {n}')
 return cfg

def build(cfg):
 v5=Path(cfg['v5_root']);out=Path(cfg['output_root'])
 (out/'AUDIT').mkdir(parents=True,exist_ok=True)
 input_manifest=v5/'PREPARED/ASZED_153/MANIFEST.csv'
 status=v5/'AUDIT/ASZED_153_PREPARE_STATUS.json'
 if not input_manifest.is_file() or not status.is_file():
  raise FileNotFoundError('V5 cache manifest or provenance missing: '+str(v5))
 source_status=jread(status)
 if source_status.get('n_prepared')!=153 or source_status.get('n_cache_failed')!=0:
  raise RuntimeError('Source V5 is not complete (153 subjects)')
 orig=pd.read_csv(input_manifest,dtype={'participant_id':str,'diagnosis':str}).fillna('')
 if orig.participant_id.duplicated().any():raise RuntimeError('V5 duplicate participant IDs')
 h=pd.read_csv(REFERENCE/'ASZED_153_CHANNEL_HEADER_AUDIT.csv',dtype={'participant_id':str}).fillna('')
 labels=pd.read_csv(REFERENCE/'ASZED_SOURCE_LABELS.csv',dtype={'subject_id':str}).fillna('')
 if h.participant_id.nunique()!=153 or labels.subject_id.nunique()!=153:
  raise RuntimeError('Bundled source provenance does not contain exactly 153 unique identifiers')
 if not set(labels.diagnosis).issubset({'HC','SZ'}):raise RuntimeError('Unexpected label vocabulary')
 sub=h[(pd.to_numeric(h.sfreq,errors='coerce')==200)&(h.eligible.astype(str).str.lower().isin(['true','1']))]
 if len(sub)!=73 or sub.participant_id.nunique()!=73 or sub.diagnosis.value_counts().to_dict()!={'SZ':49,'HC':24}:
  raise RuntimeError('ASZED 200-Hz source count/labels deviate from audited V5 evidence')
 dup=pd.read_csv(REFERENCE/'ASZED_DUPLICATE_COMPONENT_PARTICIPANTS.csv')
 affected=set(dup.participant_id)
 if len(affected)!=26 or affected&set(sub.participant_id):
  raise RuntimeError('Known cross-subject duplicate cluster overlaps 200Hz cohort or QC artifact changed')
 if set(sub.source_subset)!={'subset_1'}:
  raise RuntimeError('200 Hz participants are not a single recorded subset')
 original_label=labels.set_index('subject_id').diagnosis.to_dict()
 header=h.set_index('participant_id')
 chosen=orig[orig.participant_id.isin(sub.participant_id)].copy().sort_values('participant_id')
 if len(chosen)!=73:raise RuntimeError('V5 cache missing some of the 73 audited 200Hz participant IDs')
 for row in chosen.itertuples():
  sid=row.participant_id
  if row.diagnosis!=original_label[sid] or row.diagnosis!=header.loc[sid,'diagnosis']:
   raise RuntimeError('Participant label mismatch between V5, source spreadsheet and EDF header: '+sid)
  if 'source_filepath' in chosen.columns and str(row.source_filepath)!=str(header.loc[sid,'source_filepath']):
   raise RuntimeError('V5 cache and EDF audit source path mismatch: '+sid)
  if str(row.channels)!=','.join(source_status['common_channels']):raise RuntimeError('V5 channels differ from provenance '+sid)
  if 'sfreq' in chosen.columns and float(row.sfreq)!=200.0:raise RuntimeError('V5 manifest original sampling rate inconsistent '+sid)
  if not Path(row.cache_path).is_file():raise FileNotFoundError('Original V5 cache missing '+str(row.cache_path))
 if chosen.diagnosis.value_counts().to_dict()!={'SZ':49,'HC':24}:raise RuntimeError('Class totals wrong')
 # Hash every cached 1-s EEG window across the 73 people; do NOT clear a signal if collision is found.
 seen={}; collisions=[]; arrays={}; summary=[]; near_vectors=[];near_ids=[]
 limit=int(cfg.get('near_duplicate_windows_per_subject',8))
 for i,row in enumerate(chosen.itertuples(),1):
  with np.load(row.cache_path,allow_pickle=False) as z:
   x=np.asarray(z['X'],dtype='float32')
   ch=[str(c) for c in z['channels'].astype(str)]
  if x.ndim!=3 or x.shape[1:]!=(19,128) or ch!=source_status['common_channels'] or not np.isfinite(x).all():
   raise RuntimeError('Invalid or unverified V5 signal bag '+row.participant_id)
  if len(x)<4:raise RuntimeError('Insufficient signal windows '+row.participant_id)
  arrays[row.participant_id]=x
  for j,w in enumerate(x):
   digest=sha_array(w)
   if digest in seen and seen[digest][0]!=row.participant_id:
    collisions.append({'first_subject':seen[digest][0],'second_subject':row.participant_id,'first_window':seen[digest][1],'second_window':j,'sha256':digest})
   seen.setdefault(digest,(row.participant_id,j))
  # Within-person amplitude/offset normalization for a near-identical signal screen ONLY (not model input).
  for j in np.linspace(0,len(x)-1,min(limit,len(x))).astype(int):
   b=x[int(j)].astype('float64');b-=b.mean(axis=1,keepdims=True)
   sd=b.std(axis=1,keepdims=True); b/=np.maximum(sd,1e-7)
   v=b.reshape(-1).astype('float32');v/=max(np.linalg.norm(v),1e-7)
   near_vectors.append(v);near_ids.append(row.participant_id)
  summary.append({'participant_id':row.participant_id,'diagnosis':row.diagnosis,'sfreq_original':200,'n_windows':len(x),'cache_path':str(row.cache_path),'cache_sha256':sha_file(row.cache_path)})
  if (i%20)==0 or i==len(chosen):print(f'[QC] {i}/{len(chosen)} subjects, {len(seen)} distinct windows',flush=True)
 # Conservative near-duplicate screen over 8 uniformly sampled windows per person.
 suspicious=[]
 if near_vectors:
  mat=np.vstack(near_vectors)
  for a in range(0,len(mat),64):
   sims=mat[a:a+64]@mat.T
   for k,idx in enumerate(range(a,min(a+64,len(mat)))):
    hits=np.flatnonzero(sims[k]>=.99995)
    for j in hits:
     if idx<j and near_ids[idx]!=near_ids[j]:
      suspicious.append({'subject_1':near_ids[idx],'subject_2':near_ids[j],'corr':float(sims[k,j])})
 pd.DataFrame(summary).to_csv(out/'AUDIT/ASZED_200_CACHE_PROVENANCE.csv',index=False)
 pd.DataFrame(collisions,columns=['first_subject','second_subject','first_window','second_window','sha256']).to_csv(out/'AUDIT/EXACT_DUPLICATE_WINDOWS.csv',index=False)
 pd.DataFrame(suspicious,columns=['subject_1','subject_2','corr']).to_csv(out/'AUDIT/SUSPECTED_NEAR_DUPLICATES_SAMPLED.csv',index=False)
 report={'dataset':'ASZED_200HZ_ONLY','status':'PASS' if not collisions and not suspicious else 'BLOCKED_POSSIBLE_REUSE',
  'n':len(chosen),'n_sz':49,'n_hc':24,'sfreq_original':200,'source_subset':'subset_1',
  'unique_cache_windows_hashed':len(seen),'cross_subject_exact_duplicate_windows':len(collisions),
  'sampled_near_duplicate_pairs':len(suspicious),'sampled_near_duplicate_threshold':0.99995,
  'excluded_known_bad_256hz_clones':len(affected),
  'provenance':'V5 full-153 source spreadsheet + EDF audit + V5 preprocessed cache, frozen QC evidence',
  'limitations':'Exploratory same-device within-cohort, not external validation. Negative exact/limited near-duplicate test cannot exclude all possible overlapping recordings or clinical confounds.'}
 jwrite(out/'AUDIT/SELECTION_REPORT.json',report)
 if report['status']!='PASS':
  raise RuntimeError(f'Signal reuse detected: {len(collisions)} exact and {len(suspicious)} near duplicates; training blocked. See AUDIT.')
 target=out/'PREPARED/ASZED_153';target.mkdir(parents=True,exist_ok=True)
 fn=target/'MANIFEST.csv'
 if fn.exists():
  old=pd.read_csv(fn,dtype={'participant_id':str})
  if old.participant_id.tolist()!=chosen.participant_id.tolist() or old.cache_path.astype(str).tolist()!=chosen.cache_path.astype(str).tolist():
   raise RuntimeError('Existing selection manifest differs. Use a fresh output_root; do not overwrite trained experiment.')
 else:chosen.to_csv(fn,index=False)
 # V5 training engine specifically checks this marker before training. It describes *only* this 73-person clean subset.
 jwrite(out/'AUDIT/ASZED_153_PREPARE_STATUS.json',{'status':'READY_EXPLORATORY','n_prepared':73,'class_counts':{'SZ':49,'HC':24},
  'integrity':{'status':'PASS_200HZ_EXACT_AND_SAMPLED_NEAR_DUPLICATE_QC'},'scope':'SINGLE_DEVICE_200HZ_EXPLORATORY_NOT_EXTERNAL',
  'selection_report_sha256':sha_file(out/'AUDIT/SELECTION_REPORT.json')})
 print('[QC PASS] 73 participants (49 SZ, 24 HC), one 200Hz acquisition subset. No new EEG files written.',flush=True)
 return report

def generate_config(cfg):
 out=Path(cfg['output_root'])
 engine=dict(output_root=str(out),repeats=int(cfg.get('repeats',1)),folds=5,seeds=[int(x) for x in cfg.get('seeds',[2026,2027,2028])],
  epochs=int(cfg.get('epochs',30)),batch_size=int(cfg.get('batch_size',128)),windows_per_participant=int(cfg.get('windows_per_participant',64)),
  validation_fraction=float(cfg.get('validation_fraction',0.2)),learning_rate=float(cfg.get('learning_rate',0.0005)),weight_decay=1e-8,
  gamma=0.98,clip_z=12,device=cfg.get('device','auto'),official_repo_local=cfg.get('official_repo_local','/content/MTDNet_R11_V4'),
  official_commit='d545846321331d74684a3f86e20d9e0a7bb4b20d',official_url='https://github.com/unimib-islab/MTDNet.git')
 dst=out/'CONFIG/ASZED200_ENGINE_CONFIG.json'
 if dst.is_file() and jread(dst)!=engine:raise RuntimeError('Already initialized with different training settings. Choose a NEW output_root to avoid mixing experiments.')
 jwrite(dst,engine);return engine

def load_engine():
 p=HERE/'v5_training_engine.py'
 spec=importlib.util.spec_from_file_location('v5_training_engine',p)
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 return mod

def training(cfg,a):
 out=Path(cfg['output_root'])
 sel=out/'AUDIT/SELECTION_REPORT.json'
 if not sel.exists() or jread(sel)['status']!='PASS':raise RuntimeError('Run --action prepare first')
 if sha_file(sel)!=jread(out/'AUDIT/ASZED_153_PREPARE_STATUS.json')['selection_report_sha256']:
  raise RuntimeError('Selection report modified after QC; refuse training')
 engine_cfg=generate_config(cfg)
 v5=load_engine()
 ans=v5.cv_task(engine_cfg,'ASZED_153',int(a.start),int(a.end),run_train=(a.action=='train'))
 jwrite(out/'AUDIT/TRAIN_DRIVER_STATUS.json',ans)
 print('TRAIN DRIVER:',ans,flush=True)
 if ans.get('status') in ('BLOCKED_OFFICIAL_MODEL','BLOCKED_TOO_FEW_PER_CLASS','BLOCKED_CHANGED_EXPERIMENT'):
  raise RuntimeError('Training blocked: '+str(ans))
 return ans

def finalize(cfg):
 out=Path(cfg['output_root']);v5=load_engine()
 engine_cfg=generate_config(cfg)
 outp=v5.report(engine_cfg,'ASZED_153')
 jwrite(out/'AUDIT/REPORT_DRIVER_STATUS.json',outp)
 # Extra preflight: the reference engine report is NOT publication-ready until 15/15 jobs are complete.
 rep=out/'REPORT/ASZED_153/CV_REPORT.json'
 if rep.exists():
  obj=jread(rep)
  expected=len(engine_cfg['seeds'])*engine_cfg['repeats']*engine_cfg['folds']
  obj['scope']='ASZED-200Hz 73 subjects from subset_1; within-device CV, no external dataset transfer'
  obj['reporting_status']='COMPLETE_EXPLORATORY' if obj.get('n_completed_models')==expected and obj.get('n_unique_participants')==73 else 'PARTIAL_DO_NOT_PUBLISH_METRICS'
  obj['no_claim_of_external_validation']=True
  jwrite(rep,obj)
  print('SUMMARY:',json.dumps(obj,indent=2)[:2800],flush=True)
 return outp

def export(cfg):
 out=Path(cfg['output_root']);dest=out/'ASZED200_RESULTS_FOR_REVIEW.zip'
 allow={'AUDIT','REPORT','LOGS','CONFIG'}
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for file in out.rglob('*'):
   if file==dest or not file.is_file() or file.stat().st_size>15*1024*1024:continue
   if file.relative_to(out).parts[0] in allow and file.suffix.lower() in {'.csv','.json','.txt','.log','.png','.pdf'}:
    z.write(file,file.relative_to(out))
  for p in sorted((out/'TRAIN/ASZED_153').glob('job*/metrics.json')):
   z.write(p,p.relative_to(out))
   pred=p.parent/'test_predictions.csv'
   if pred.exists():z.write(pred,pred.relative_to(out))
 print('EXPORTED:',dest,'MB',round(dest.stat().st_size/(1024**2),2),flush=True)

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--config',required=True)
 p.add_argument('--action',choices=['prepare','plan','train','report','export'],required=True)
 p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=0)
 a=p.parse_args();cfg=load_cfg(a.config)
 try:
  if a.action=='prepare':build(cfg)
  elif a.action in ('plan','train'):training(cfg,a)
  elif a.action=='report':finalize(cfg)
  elif a.action=='export':export(cfg)
 except Exception as e:
  out=Path(cfg['output_root']);out.mkdir(parents=True,exist_ok=True)
  jwrite(out/'AUDIT/DRIVER_ERROR.json',{'action':a.action,'error':repr(e),'traceback':traceback.format_exc()})
  raise

if __name__=='__main__':main()
