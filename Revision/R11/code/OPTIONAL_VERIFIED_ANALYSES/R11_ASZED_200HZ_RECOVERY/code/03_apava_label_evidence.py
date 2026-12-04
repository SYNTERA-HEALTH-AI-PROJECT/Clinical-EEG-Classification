"""Optional APAVA/OSF JBYSN label provenance inventory; cannot assume ID ↔ raw MAT linkage.
Source: Medformer publishes a processed `Label/label.npy` with [class code, participant_id].
This *only* audits candidates. It does not write a training label CSV by guessing.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--label-npy',required=True);p.add_argument('--output',required=True);a=p.parse_args()
file=Path(a.label_npy)
if not file.is_file():raise FileNotFoundError(file)
y=np.load(file,allow_pickle=False)
if y.ndim!=2 or y.shape!=(23,2):raise RuntimeError('Expected processed APAVA Label/label.npy [23,2] rows [label,subject_id]')
if not np.all(np.isfinite(y)):raise RuntimeError('Non-finite labels')
if not (np.unique(y[:,0]).size==2 and set(y[:,0].astype(int))=={0,1} and set(y[:,1].astype(int))==set(range(1,24))):
 raise RuntimeError('Label code, identity or row structure not validated')
if not (y.astype(int)==y).all():raise RuntimeError('Non-integer class/subject codes')
df=pd.DataFrame({'source_subject_id':y[:,1].astype(int),'source_class_code_UNVERIFIED_DIRECTION':y[:,0].astype(int)})
if df.source_subject_id.duplicated().any():raise RuntimeError('Repeated ID')
df=df.sort_values('source_subject_id').reset_index(drop=True)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
df.to_csv(out/'APAVA_MEDFORMER_LABEL_CODES_CANDIDATE_ONLY.csv',index=False)
report={'n_subjects':23,'code_counts':df.source_class_code_UNVERIFIED_DIRECTION.value_counts().to_dict(),
 'status':'UNVERIFIED_ID_AND_LABEL_DIRECTION','do_not_train':True,
 'verification_required':'Confirm code 0/1 meaning and prove exact source_subject_id maps to preproctrialsNN.mat using documented original preprocessing script or source-author metadata.',
 'reference':'https://github.com/DL4mHealth/Medformer and https://osf.io/jbysn/'}
(out/'APAVA_SOURCE_LINKAGE_READINESS.json').write_text(json.dumps(report,indent=2))
print('APAVA CANDIDATE CLASS CODES ONLY:',report)
