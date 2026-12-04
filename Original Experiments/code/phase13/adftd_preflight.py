"""Read-only, fail-closed inventory of ds004504. Does not need GPU or MTDNet."""
import argparse, json, sys
from pathlib import Path
from collections import Counter
from adftd_common import subjects_table,split_audit,find_derivative_set,sha256

def run(root):
 root=Path(root).expanduser().resolve()
 if not root.is_dir():raise FileNotFoundError(f'Download not found: {root}')
 df=subjects_table(root)
 binary=split_audit(df); tri=split_audit(df,True)
 files=[p for p in root.rglob('*') if p.is_file()]
 obj={'dataset':'OpenNeuro ds004504','root':str(root),'participants':len(df),
      'group_counts':df.Group.value_counts().to_dict(),
      'extensions':dict(Counter(p.suffix.lower() for p in files)),
      'derivatives_present':(root/'derivatives').is_dir(),
      'metadata_sha256':sha256(root/'participants.tsv'),
      'binary_splits':dict(Counter(r['split'] for r in binary)),
      'three_class_splits':dict(Counter(r['split'] for r in tri)),
      'raw_eeg_count':len(list(root.glob('sub-*/eeg/*.set'))),
      'derivative_eeg_count':0,'signal_files':{},'issues':[]}
 desc=root/'dataset_description.json'
 if desc.exists():
  d=json.loads(desc.read_text(encoding='utf-8-sig'));obj['bids_name']=d.get('Name');obj['bids_version']=d.get('BIDSVersion');obj['dataset_description_sha256']=sha256(desc)
 for s in df.participant_id:
  try:
   p=find_derivative_set(root,s);obj['signal_files'][s]=str(p.relative_to(root))
   if p.stat().st_size<2048:obj['issues'].append(f'{s}: suspiciously small .set file')
  except Exception as ex:obj['issues'].append(str(ex))
 obj['derivative_eeg_count']=len(obj['signal_files'])
 obj['status']='READY_TO_INSPECT_SIGNAL' if not obj['issues'] and len(obj['signal_files'])==88 else 'BLOCKED'
 return obj

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',default='Phase15_ADFTD_Preflight.json');a=ap.parse_args()
 try: result=run(a.root)
 except Exception as e:
  result={'status':'BLOCKED','error':str(e)}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
 print(json.dumps({k:v for k,v in result.items() if k!='signal_files'},indent=2,ensure_ascii=False))
 if result['status']=='BLOCKED':sys.exit(2)
