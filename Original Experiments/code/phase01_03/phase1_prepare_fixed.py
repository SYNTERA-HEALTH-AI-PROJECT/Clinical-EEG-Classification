"""ASEEG Phase 1: auditable conservative epoch screening and subject-safe splits.
For Google Colab. This is research preprocessing, not certified clinical artifact removal.
The 128-Hz released data are ALREADY band-pass/notch filtered; no repeat filtering.
"""
import argparse, json, math, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import loadmat
import h5py
from sklearn.model_selection import StratifiedKFold

FS = 128
CHANNELS = 19
MISSING_EO = {'sz4','sz15','sz18','sz19'}

def canonical_file(path):
    p=Path(path)
    sid=re.sub(r'\s+', '', p.stem).lower()
    names=[s.lower() for s in p.parts]
    if sid.startswith('sz') and 'sz' in names: group='SZ'
    elif sid.startswith('n') and 'normal' in names: group='HC'
    else: raise ValueError(f'Ambiguous path/label: {p}')
    cond=[x for x in names if x in ('ec','eo')]
    if not cond: raise ValueError(f'No EC/EO in path: {p}')
    return sid, cond[-1].upper(),group

def scan_files(root):
    rows=[]; seen=set()
    for p in sorted(Path(root).rglob('*.mat')):
        sid, cond,group=canonical_file(p)
        if (sid,cond) in seen: raise RuntimeError(f'Duplicate subject condition: {sid} {cond}')
        seen.add((sid,cond))
        rows.append(dict(subject_id=sid,condition=cond,diagnosis=group,path=str(p)))
    if not rows: raise RuntimeError(f'No MAT files under {root}; extract EC.rar / EO.rar first')
    return pd.DataFrame(rows)

def read_signal(path):
    """Read released ASEEG MATLAB files, including MATLAB v7.3/HDF5."""
    path=str(path)
    if h5py.is_hdf5(path):
        with h5py.File(path,'r') as h:
            if 'preprocessed_data' not in h:
                raise ValueError(f'Missing preprocessed_data in {path}; keys={list(h.keys())}')
            x=np.asarray(h['preprocessed_data'][()],dtype=np.float32)
    else:
        d=loadmat(path)
        if 'preprocessed_data' not in d:
            raise ValueError(f'Missing preprocessed_data in {path}; keys={list(d)}')
        x=np.asarray(d['preprocessed_data'],dtype=np.float32)
    if x.ndim != 2:
        raise ValueError((path,x.shape))
    if x.shape[1]==CHANNELS and x.shape[0]>CHANNELS:
        x=x.T
    elif x.shape[0]!=CHANNELS:
        raise ValueError(f'Invalid channel axis in {path}: {x.shape}')
    if not np.isfinite(x).all():
        raise ValueError(f'NaN/Inf in {path}')
    return np.ascontiguousarray(x)

def make_folds(meta,n_splits=5,seed=2026):
    d=meta.sort_values('subject_id').reset_index(drop=True).copy()
    d['stratum']=d['diagnosis'].astype(str)+'_'+d['sex'].astype(str)
    c=d.groupby('stratum').size()
    if c.min()<n_splits: raise ValueError(f'Too few per diagnosis+sex stratum: {c.to_dict()}')
    splitter=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    d['test_fold']=-1
    for k,(_,te) in enumerate(splitter.split(d,d['stratum'])):
        d.loc[te,'test_fold']=k
    out=[]
    for k in range(n_splits):
        val=(k+1)%n_splits
        for _,r in d.iterrows():
            role='test' if r.test_fold==k else ('val' if r.test_fold==val else 'train')
            out.append(dict(outer_fold=k+1,role=role,subject_id=r.subject_id,
                            diagnosis=r.diagnosis,sex=r.sex,age=r.age))
    o=pd.DataFrame(out)
    assert not o.duplicated(['outer_fold','subject_id']).any()
    assert o.groupby(['outer_fold','subject_id']).role.nunique().max()==1
    assert set(o.groupby('subject_id').apply(lambda v: int((v.role=='test').sum())).values)=={1}
    return o

def epoch_screen(x,epoch_seconds=5,raw_unit='uV',max_ptp_uV=300.,max_jump_uV=150.,flat_std_uV=0.05):
    # Data units in the released MATLAB files must be verified against acquisition metadata.
    factor={'uV':1.,'V':1e6,'mV':1e3}[raw_unit]
    x=x*factor
    win=round(FS*epoch_seconds)
    n=x.shape[1]//win
    if n==0: raise ValueError('Recording shorter than one epoch')
    epochs=x[:,:n*win].reshape(CHANNELS,n,win).transpose(1,0,2).copy()
    ptp=np.ptp(epochs,axis=2); std=epochs.std(axis=2)
    jump=np.max(np.abs(np.diff(epochs,axis=2)),axis=(1,2))
    hard=(ptp>max_ptp_uV).any(axis=1)
    flat=(std<flat_std_uV).any(axis=1)
    step=jump>max_jump_uV
    keep=~(hard|flat|step)
    # Non-learned descriptive score only: it is not a validated artifact probability.
    q=np.exp(-0.5*(np.max(ptp,axis=1)/max_ptp_uV)**2-0.5*(jump/max_jump_uV)**2)
    reason=[';'.join(s for flag,s in [(hard[i],'ptp'),(flat[i],'flat'),(step[i],'jump')] if flag) or 'retained' for i in range(n)]
    return epochs, keep, q.astype(np.float32), reason, dict(ptp=ptp.max(1),jump=jump)

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--input-root',required=True)
    ap.add_argument('--metadata',required=True,help='Corrected subject_manifest CSV from the previous audit')
    ap.add_argument('--out',required=True)
    ap.add_argument('--raw-unit',choices=['uV','mV','V'],default='uV')
    ap.add_argument('--unit-confirmed',action='store_true',help='Affirm raw MAT units after reviewing physical amplitudes')
    ap.add_argument('--unit-evidence',default='',help='Document the evidence supporting the working amplitude unit')
    ap.add_argument('--epoch-seconds',type=int,default=5)
    ap.add_argument('--max-ptp-uv',type=float,default=300)
    ap.add_argument('--max-jump-uv',type=float,default=150)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--allow-nonstandard-inventory',action='store_true')
    a=ap.parse_args(argv)
    if not a.unit_confirmed: raise ValueError('CHECK signal units first, then pass --unit-confirmed. Audit values are in stored units, not guaranteed uV.')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    inv=scan_files(a.input_root)
    print(inv.groupby(['condition','diagnosis']).size().to_string())
    if not a.allow_nonstandard_inventory:
        assert len(inv)==198, f'Expected 198 files, found {len(inv)}'
        assert inv.query('condition=="EC"').subject_id.nunique()==101
        assert inv.query('condition=="EO"').subject_id.nunique()==97
        miss=set(inv.query('condition=="EC"').subject_id)-set(inv.query('condition=="EO"').subject_id)
        assert miss==MISSING_EO, f'Missing EO mismatch: {miss}'
    meta=pd.read_csv(a.metadata,dtype={'subject_id':str})
    meta['subject_id']=meta.subject_id.str.replace(' ','',regex=False).str.lower()
    required={'subject_id','diagnosis','sex','age'}
    if not required.issubset(meta.columns): raise ValueError(f'Metadata missing {required-set(meta.columns)}')
    assert not meta.subject_id.duplicated().any()
    assert set(inv.subject_id)==set(meta.subject_id), 'Subject inventory differs from metadata'
    # Freeze actual published Excel values; do not correct sz21 age or group sex to match article.
    meta.to_csv(out/'subject_manifest_final_TEAM_ONLY.csv',index=False)
    folds=make_folds(meta,seed=a.seed)
    folds.to_csv(out/'subject_folds.csv',index=False)
    check=inv.merge(folds,on=['subject_id','diagnosis'],validate='many_to_many')
    assert not check.duplicated(['outer_fold','subject_id','condition']).any()
    check[['outer_fold','role','subject_id','condition','diagnosis','sex']].to_csv(out/'recording_folds.csv',index=False)
    inv.to_csv(out/'recording_inventory.csv',index=False)
    record_rows=[];epoch_rows=[]
    for row in inv.itertuples(index=False):
        signal=read_signal(row.path)
        E,keep,q,reason,extra=epoch_screen(signal,a.epoch_seconds,a.raw_unit,a.max_ptp_uv,a.max_jump_uv)
        dest=out/'processed'/row.condition/f'{row.subject_id}.npz'
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,x=E[keep],quality=q[keep],
                            original_indices=np.flatnonzero(keep).astype(np.int32),
                            total_epoch_count=np.array([len(keep)],dtype=np.int32))
        record_rows.append(dict(subject_id=row.subject_id,diagnosis=row.diagnosis,condition=row.condition,
            n_samples=signal.shape[1],seconds=signal.shape[1]/FS,
            n_epochs=len(keep),n_retained=int(keep.sum()),n_rejected=int((~keep).sum()),
            retention=float(keep.mean()),tail_seconds=(signal.shape[1]%round(FS*a.epoch_seconds))/FS,
            output=str(dest)))
        for i in range(len(keep)):
            epoch_rows.append(dict(subject_id=row.subject_id,diagnosis=row.diagnosis,condition=row.condition,
                epoch_index=i,start_sec=i*a.epoch_seconds,retained=bool(keep[i]),reason=reason[i],
                max_ptp_uV=float(extra['ptp'][i]),max_jump_uV=float(extra['jump'][i]),
                descriptive_quality=float(q[i])))
    rec=pd.DataFrame(record_rows);ep=pd.DataFrame(epoch_rows)
    rec.to_csv(out/'recording_qc_report.csv',index=False);ep.to_csv(out/'segment_manifest.csv',index=False)
    rec=rec.merge(meta[['subject_id','sex']],on='subject_id',validate='many_to_one')
    ret=rec.groupby(['condition','diagnosis','sex'],as_index=False)[['n_epochs','n_retained','n_rejected']].sum()
    ret['retention']=ret.n_retained/ret.n_epochs
    ret.to_csv(out/'retention_by_group.csv',index=False)
    rec.query('retention < 0.5 or n_retained == 0').to_csv(out/'manual_qc_review.csv',index=False)
    cfg={k:v for k,v in vars(a).items()};cfg.update(fs=FS,n_channels=CHANNELS,preprocessing='released filtering/downsampling retained; no extra filtering',unit_scale_verified_by_user=True,unit_evidence=a.unit_evidence,
             artifact_policy='fixed, transparent exploratory epoch screening; not clinical artifact-free certification',
             metadata_discrepancy='sz21 age and SZ sex discrepancy unresolved: preserve release values',medication='unavailable')
    (out/'preprocessing_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    report=f'''# ASEEG Phase 1 audit\n\nRecording counts:\n{inv.groupby(['condition','diagnosis']).size().to_string()}\n\nSubjects: {len(meta)}. Retained epochs: {int(rec.n_retained.sum())}/{int(rec.n_epochs.sum())}.\n\nNo file was automatically removed due to a short recording. An unfilled bag (0 retained segments) requires manual review.\n\nImportant: the artifact thresholds are fixed exploratory screening values and must be inspected before any biological interpretation of XAI. The released data are already filtered and downsampled. Metadata discrepancy with the article remains unresolved. Medication data unavailable.\n'''
    (out/'PHASE1_REPORT.md').write_text(report,encoding='utf-8')
    print(report)
    if (rec.n_retained==0).any(): raise RuntimeError('Some recordings have no surviving segment. Review manual_qc_review.csv; do not silently drop subjects.')
    return out
if __name__=='__main__': main()
