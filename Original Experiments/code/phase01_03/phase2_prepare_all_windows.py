#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASEEG Phase 2A — reconstruct the historical all_windows data contract.

This is DATA PREPARATION ONLY. It does not train the Phase2B pilot and does not
change the frozen participant folds.

Contract required by the archived Phase2B and official-MTDNet Phase3 notebooks:
  root/
    subject_manifest.csv
    segment_manifest.csv
    subjects/<subject_id>.npz

Each NPZ contains:
  X        : [n_windows, 19, 128] float32
  starts   : start sample index for each 1-s window
  retained : boolean mask; all True for the all-windows policy
  sfreq    : 128.0
  label    : 0=HC, 1=SZ

Segmentation:
  1.0 s windows = 128 samples
  0.5 s hop     = 64 samples
  no padding; incomplete tail is discarded

Historical reviewed contract:
  101 EC subjects
  60,417 total windows
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

FS=128
CHANNELS=19
WIN=128
HOP=64
EXPECTED_SUBJECTS=101
EXPECTED_WINDOWS=60417

def canonical_sid(p: Path):
    return p.stem.replace(' ','').lower()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw-ec-root',required=True,
                    help='Directory containing the extracted official EC .mat files recursively')
    ap.add_argument('--phase1-root',required=True,
                    help='ASEEG_PHASE1 directory with frozen metadata/folds')
    ap.add_argument('--phase1-code-dir',required=True,
                    help='Directory containing phase1_prepare_fixed.py')
    ap.add_argument('--out',required=True)
    args=ap.parse_args()

    raw=Path(args.raw_ec_root)
    p1=Path(args.phase1_root)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    (out/'subjects').mkdir(exist_ok=True)

    sys.path.insert(0,str(Path(args.phase1_code_dir)))
    from phase1_prepare_fixed import read_signal

    meta_path=p1/'subject_manifest_final_TEAM_ONLY.csv'
    folds_path=p1/'subject_folds.csv'
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    if not folds_path.exists():
        raise FileNotFoundError(folds_path)

    meta=pd.read_csv(meta_path,dtype={'subject_id':str})
    meta['subject_id']=meta.subject_id.str.replace(' ','',regex=False).str.lower()
    if len(meta)!=EXPECTED_SUBJECTS or not meta.subject_id.is_unique:
        raise RuntimeError(f'Expected 101 unique Phase-1 subjects, got {len(meta)}')

    files={}
    for p in raw.rglob('*.mat'):
        sid=canonical_sid(p)
        if sid in files:
            raise RuntimeError(f'Duplicate EC file for {sid}: {files[sid]} and {p}')
        files[sid]=p

    missing=sorted(set(meta.subject_id)-set(files))
    extra=sorted(set(files)-set(meta.subject_id))
    if missing or extra:
        raise RuntimeError(f'EC raw inventory mismatch. missing={missing}, extra={extra}')

    subject_rows=[]
    segment_rows=[]
    total=0

    for r in meta.sort_values('subject_id').itertuples(index=False):
        sid=str(r.subject_id)
        diagnosis=str(r.diagnosis)
        label=1 if diagnosis=='SZ' else 0
        x=read_signal(files[sid]).astype(np.float32,copy=False)

        if x.shape[0]!=CHANNELS:
            raise RuntimeError(f'{sid}: expected 19 channels, got {x.shape}')
        if x.shape[1] < WIN:
            raise RuntimeError(f'{sid}: recording shorter than 1 s')

        starts=np.arange(0, x.shape[1]-WIN+1, HOP, dtype=np.int32)
        X=np.stack([x[:,s:s+WIN] for s in starts],axis=0).astype(np.float32,copy=False)
        retained=np.ones(len(X),dtype=bool)  # policy=all

        dest=out/'subjects'/f'{sid}.npz'
        np.savez_compressed(
            dest,
            X=X,
            starts=starts,
            retained=retained,
            sfreq=np.asarray(FS,dtype=np.float32),
            label=np.asarray(label,dtype=np.int64),
        )

        subject_rows.append({
            'subject_id':sid,
            'diagnosis':diagnosis,
            'label':label,
            'sex':getattr(r,'sex',None),
            'age':getattr(r,'age',None),
            'n_segments':len(X),
            'n_retained':len(X),
            'policy':'all',
            'n_samples':x.shape[1],
            'duration_sec':x.shape[1]/FS,
            'source_file':str(files[sid]),
        })
        for j,s in enumerate(starts):
            segment_rows.append({
                'subject_id':sid,
                'diagnosis':diagnosis,
                'label':label,
                'segment_index':j,
                'start_sample':int(s),
                'start_sec':float(s/FS),
                'retained':True,
            })
        total += len(X)
        print(f'{sid}: {len(X)} windows; cumulative={total}',flush=True)

    subjects=pd.DataFrame(subject_rows)
    segments=pd.DataFrame(segment_rows)

    required_manifest={'subject_id','diagnosis','label','n_segments','n_retained','policy'}
    missing_manifest=required_manifest-set(subjects.columns)
    if missing_manifest:
        raise RuntimeError(f'Phase-3 manifest contract missing columns: {sorted(missing_manifest)}')
    if not (subjects['n_segments'].to_numpy()==subjects['n_retained'].to_numpy()).all():
        raise RuntimeError('all_windows policy requires n_retained == n_segments for every subject.')

    if len(subjects)!=EXPECTED_SUBJECTS:
        raise RuntimeError(f'Expected 101 subjects, got {len(subjects)}')
    if len(segments)!=EXPECTED_WINDOWS:
        raise RuntimeError(
            f'Historical all_windows contract expected 60,417 windows; got {len(segments)}. '
            'Do not continue to training. Verify raw files and segmentation.'
        )
    if len(list((out/'subjects').glob('*.npz')))!=EXPECTED_SUBJECTS:
        raise RuntimeError('NPZ subject count mismatch')

    # Spot-check all NPZ shapes and labels.
    for r in subjects.itertuples(index=False):
        with np.load(out/'subjects'/f'{r.subject_id}.npz',allow_pickle=False) as z:
            if z['X'].ndim!=3 or tuple(z['X'].shape[1:])!=(19,128):
                raise RuntimeError(f'{r.subject_id}: bad X shape {z["X"].shape}')
            if len(z['retained'])!=len(z['X']) or not z['retained'].all():
                raise RuntimeError(f'{r.subject_id}: all_windows retained mask is invalid')
            if int(z['label']) != int(r.label):
                raise RuntimeError(f'{r.subject_id}: label mismatch')

    subjects.to_csv(out/'subject_manifest.csv',index=False)
    segments.to_csv(out/'segment_manifest.csv',index=False)

    cfg={
        'status':'ASEEG_PHASE2A_ALL_WINDOWS_COMPLETE',
        'sampling_rate_hz':FS,
        'channels':CHANNELS,
        'window_samples':WIN,
        'window_seconds':1.0,
        'hop_samples':HOP,
        'hop_seconds':0.5,
        'policy':'all',
        'padding':False,
        'subjects':len(subjects),
        'windows':len(segments),
        'label_mapping':{'HC':0,'SZ':1},
        'folds':'reuse ASEEG_PHASE1/subject_folds.csv; no regeneration',
        'downstream_consumer':'train_official_aseeg.py',
        'note':'Reconstructed from the archived Phase2B/Phase3 input contract and validated against the supplied official ASEEG training script.'
    }
    (out/'preparation_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(json.dumps(cfg,indent=2))

if __name__=='__main__':
    main()
