"""Prespecified conservative QC sensitivity: one-neighbor guard on Phase4A strict keep mask.
No rejected/unassessed window is recovered. Identity/start/fold/label preserved.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def build(src, dest, radius=1):
    q=pd.read_csv(src)
    required={'subject_id','npz_index','start_sample','fold','label','qc_status','retained_qc'}
    assert required.issubset(q), required-set(q)
    assert len(q)==60417 and q.duplicated(['subject_id','npz_index']).sum()==0
    assert q.qc_status.value_counts().to_dict()=={'KEEP_AUDITED':54754,'REJECT_PHASE1':5655,'UNASSESSED':8}
    assert q.retained_qc.astype(int).eq(q.qc_status.eq('KEEP_AUDITED').astype(int)).all()
    q=q.sort_values(['subject_id','npz_index']).reset_index(drop=True)
    new=np.zeros(len(q),dtype=bool)
    for sid, ix in q.groupby('subject_id',sort=False).indices.items():
        ix=np.asarray(ix); g=q.iloc[ix]; indices=g.npz_index.to_numpy(int)
        assert np.array_equal(indices,np.arange(len(indices))), sid
        good=g.retained_qc.to_numpy(bool)
        guarded=good.copy()
        for offset in range(1,radius+1):
            # Existing neighbors only. At recording boundary no fictional neighbor is required.
            guarded[offset:] &= good[:-offset]
            guarded[:-offset] &= good[offset:]
        new[ix]=guarded
    assert np.all(~new | q.retained_qc.to_numpy(bool))
    assert q.loc[new].groupby('subject_id').size().size==101, 'A subject would lose its entire bag'
    guarded=q.copy()
    guarded['retained_qc']=new.astype(int)
    guarded.loc[q.retained_qc.astype(bool)&~new,'qc_status']='REJECT_GUARD'
    assert guarded.loc[guarded.retained_qc.eq(1),'qc_status'].eq('KEEP_AUDITED').all()
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    guarded.to_csv(dest,index=False)
    report={'policy':f'Phase4A strict KEEP_AUDITED plus exclusion of {radius} adjacent overlapping 1-second windows on each side of excluded windows',
            'no_previously_rejected_or_unassessed_windows_reintroduced':True,
            'source_sha256':digest(src),'generated_sha256':digest(dest),'radius':radius,
            'n_total':len(q),'n_strict':int(q.retained_qc.sum()),'n_guard':int(new.sum()),
            'additional_excluded':int(q.retained_qc.sum()-new.sum()),
            'status_counts':guarded.qc_status.value_counts().to_dict(),
            'minimum_per_subject':int(guarded.groupby('subject_id').retained_qc.sum().min())}
    dest.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return guarded

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--strict',required=True);p.add_argument('--out',required=True);p.add_argument('--radius',type=int,default=1,choices=[1,2]);a=p.parse_args()
    build(a.strict,a.out,a.radius)
