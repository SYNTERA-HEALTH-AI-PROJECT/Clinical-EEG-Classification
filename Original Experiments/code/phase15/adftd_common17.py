
from pathlib import Path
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
TRI_LABEL={'C':0,'F':1,'A':2}
GROUP_NAME={'C':'HC','F':'FTD','A':'AD'}

def sid(n): return f'sub-{n:03d}'

def split_threeclass():
    rows=[]
    for role, ns in SPLIT_TRI.items():
        for i in ns:
            group='A' if i<=36 else ('C' if i<=65 else 'F')
            rows.append({'split':role,'subject_id':sid(i),'Group':group,'label':TRI_LABEL[group]})
    df=pd.DataFrame(rows)
    assert len(df)==88 and df.subject_id.nunique()==88
    assert df.split.value_counts().to_dict()=={'train':51,'val':18,'test':19}
    return df
