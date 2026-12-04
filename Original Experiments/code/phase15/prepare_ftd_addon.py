
import argparse, json, os, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from adftd_common17 import CANONICAL, split_threeclass

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def find_set(root, sid):
    cand=sorted(p for p in (Path(root)/'derivatives').rglob('*.set') if sid in p.parts and p.is_file())
    if len(cand)!=1:
        raise RuntimeError(f'{sid}: expected exactly one derivative .set file; got {len(cand)}')
    if cand[0].stat().st_size < 1000:
        raise RuntimeError(f'{cand[0]} looks incomplete')
    return cand[0]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root', default=r'D:\MTDNet_DATASETS\ds004504')
    ap.add_argument('--out', default=r'D:\MTDNet_DATASETS\Phase17_ADFTD_FTD_ADDON')
    ap.add_argument('--zip-out', default=r'D:\MTDNet_DATASETS\Phase17_ADFTD_FTD_addon.zip')
    args=ap.parse_args()

    root=Path(args.root)
    participants=root/'participants.tsv'
    if not participants.is_file():
        raise FileNotFoundError(f'Missing {participants}')
    df=pd.read_csv(participants, sep='\t')
    if not {'participant_id','Group'}.issubset(df.columns):
        raise RuntimeError('participants.tsv missing participant_id/Group')
    df['Group']=df.Group.astype(str).str.strip().str.upper()
    ftd=df[df.Group.eq('F')].copy()
    expected={f'sub-{i:03d}' for i in range(66,89)}
    if set(ftd.participant_id)!=expected or len(ftd)!=23:
        raise RuntimeError(f'Unexpected FTD cohort: n={len(ftd)}')

    import mne
    out=Path(args.out)
    if out.exists():
        import shutil; shutil.rmtree(out)
    data_dir=out/'ftd_addon'/'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    ann=[]; audit=[]
    for k,s in enumerate(sorted(expected),1):
        p=find_set(root,s)
        raw=mne.io.read_raw_eeglab(str(p), preload=False, verbose='ERROR')
        try:
            if abs(float(raw.info['sfreq'])-500.0)>1e-6:
                raise RuntimeError(f'{s}: expected 500 Hz, got {raw.info["sfreq"]}')
            missing=[c for c in CANONICAL if c not in raw.ch_names]
            if missing: raise RuntimeError(f'{s}: missing canonical channels {missing}')
            picks=[raw.ch_names.index(c) for c in CANONICAL]
            nsec=raw.n_times//500
            nseg=0
            for sec in range(nsec):
                x=raw.get_data(picks=picks,start=sec*500,stop=(sec+1)*500)*1e6
                x=np.asarray(x,dtype=np.float32)
                if x.shape!=(19,500) or not np.isfinite(x).all():
                    continue
                fn=f'{s}_seg{sec:06d}.npy'
                np.save(data_dir/fn, np.ascontiguousarray(x))
                ann.append({'crop_file':fn,'label':1,'original_rec':s})
                nseg+=1
            if nseg==0: raise RuntimeError(f'{s}: no usable 1-s windows')
            audit.append({'subject_id':s,'Group':'F','source_file':str(p.relative_to(root)),
                          'source_sha256':sha256(p),'n_segments':nseg})
            print(f'[{k}/23] {s}: {nseg} windows', flush=True)
        finally:
            raw.close()

    pd.DataFrame(ann).to_csv(out/'ftd_addon'/'annot_ftd_only.csv', index=False)
    split_threeclass().to_csv(out/'ftd_addon'/'phase17_author_threeclass_subject_split.csv', index=False)
    pd.DataFrame(audit).to_csv(out/'ftd_addon'/'ftd_subject_audit.csv', index=False)
    provenance={'status':'FTD_ADDON_READY','source':'OpenNeuro ds004504 public derivatives',
                'n_ftd_subjects':23,'n_ftd_windows':len(ann),'input_channels':CANONICAL,
                'sampling_hz':500,'window_seconds':1.0,'hop_seconds':1.0,'units':'microvolts'}
    (out/'ftd_addon'/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')

    zout=Path(args.zip_out);zout.parent.mkdir(parents=True,exist_ok=True)
    if zout.exists():zout.unlink()
    with zipfile.ZipFile(zout,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((out/'ftd_addon').rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out))
    print('FTD addon ZIP:',zout)
    print('Size MB:',round(zout.stat().st_size/1024/1024,1))

if __name__=='__main__': main()
