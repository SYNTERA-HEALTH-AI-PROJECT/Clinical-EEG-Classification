"""Fixed, source-verified subject cohorts for OpenNeuro ds004504 and official MTDNet split.
No diagnosis is inferred from subject ID alone: participants.tsv is independently checked.
"""
from pathlib import Path
import json, hashlib
import pandas as pd

CANONICAL = ['Fp1','Fp2','F7','F3','Fz','F4','F8','T3','C3','Cz','C4','T4','T5','P3','Pz','P4','T6','O1','O2']
SPLIT_BIN = {
 'train': list(range(1,22))+list(range(37,54)),
 'val': list(range(22,29))+list(range(54,60)),
 'test': list(range(29,37))+list(range(60,66))}
SPLIT_TRI = {
 'train': SPLIT_BIN['train']+list(range(66,79)),
 'val': SPLIT_BIN['val']+list(range(79,84)),
 'test': SPLIT_BIN['test']+list(range(84,89))}
EXPECTED_COUNTS={'A':36,'C':29,'F':23}
GROUP_NAME={'A':'AD','C':'HC','F':'FTD'}
BIN_LABEL={'C':0,'A':1}
TRI_LABEL={'C':0,'F':1,'A':2}

def sid(n): return f'sub-{n:03d}'
def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
 return h.hexdigest()
def subjects_table(root, full=True):
 p=Path(root)/'participants.tsv'
 if not p.is_file(): raise FileNotFoundError(f'Missing {p}. Dataset download incomplete.')
 df=pd.read_csv(p,sep='\t',dtype={'participant_id':str})
 if not {'participant_id','Group'}.issubset(df.columns): raise ValueError(f'Missing columns in participants.tsv: {df.columns.tolist()}')
 if df.participant_id.isna().any() or df.participant_id.duplicated().any(): raise ValueError('Missing or duplicate subject ID')
 df['Group']=df['Group'].str.strip().str.upper()
 if not df.Group.isin(EXPECTED_COUNTS).all(): raise ValueError('Unexpected diagnosis coding; inspect original participants.tsv')
 expected={sid(i) for i in range(1,89)}
 if full and (set(df.participant_id)!=expected or df.Group.value_counts().to_dict()!=EXPECTED_COUNTS):
  raise ValueError(f'Unexpected cohort: IDs={len(set(df.participant_id))}, groups={df.Group.value_counts().to_dict()}')
 for _,r in df.iterrows():
  n=int(r.participant_id.split('-')[-1]); expected_group='A' if n<=36 else 'C' if n<=65 else 'F'
  if r.Group!=expected_group: raise ValueError(f'Subject/group mapping mismatch: {r.participant_id}, {r.Group} (expected {expected_group})')
 return df

def split_audit(df, three_class=False):
 cohort=SPLIT_TRI if three_class else SPLIT_BIN
 ids=[sid(i) for x in cohort.values() for i in x]
 if len(ids)!=len(set(ids)): raise AssertionError('Overlapping subject-level split')
 expected=df if three_class else df[df.Group.isin(['A','C'])]
 if set(ids)!=set(expected.participant_id):raise AssertionError('Split does not match expected participant cohort')
 return [{'split':role,'subject_id':sid(i),'Group':expected.set_index('participant_id').loc[sid(i),'Group'],
          'label':(TRI_LABEL if three_class else BIN_LABEL)[expected.set_index('participant_id').loc[sid(i),'Group']]}
         for role,ns in cohort.items() for i in ns]

def find_derivative_set(root, person):
 root=Path(root); cand=sorted(p for p in (root/'derivatives').rglob('*.set') if person in p.parts and p.is_file())
 if len(cand)!=1:
  raise ValueError(f'{person}: expected exactly one derivative .set file, got {len(cand)}: {[str(p) for p in cand[:5]]}')
 if cand[0].stat().st_size<1000:raise ValueError(f'{cand[0]} is tiny: possibly annex pointer or incomplete download')
 return cand[0]
