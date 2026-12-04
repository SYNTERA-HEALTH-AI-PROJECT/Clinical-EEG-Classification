"""R11-only repair of missing Moscow metadata. No R09 or R10 file is edited.

Evidence: all 150 R09 Moscow test folds are reconstituted from saved predictions,
with the original R09 stratified split algorithm, and source files verified.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text())
    source=Path(cfg['source_root']); r09=Path(cfg['r09_output_root']); out=Path(cfg['r11_output_root'])
    jobs_path=r09/'01_JOBS/R09_ASSIGNMENTS.csv'
    jobs=pd.read_csv(jobs_path)
    jobs=jobs[(jobs.stage=='P1_WITHIN')&(jobs.target=='MOSCOW_SZ')].copy()
    if len(jobs)!=150:raise RuntimeError(f'Expected 150 reference Moscow jobs, found {len(jobs)}')
    label_map={}
    predicted={}
    for job in jobs.itertuples():
        q=r09/'02_RUNS/P1_WITHIN'/f'job{int(job.job_id):05d}'/'test_predictions.csv'
        df=pd.read_csv(q,dtype={'participant_id':str})
        if not {'dataset_id','participant_id','y_true'}.issubset(df.columns):raise ValueError(f'Bad prediction format: {q}')
        if set(df.dataset_id)!={'MOSCOW_SZ'}:raise ValueError(f'Wrong dataset in {q}')
        if df.participant_id.duplicated().any():raise RuntimeError(f'Duplicate test participant in {q}')
        y=dict(zip(df.participant_id,df.y_true.astype(int)))
        for sid,lab in y.items():
            if lab not in (0,1):raise RuntimeError(f'Invalid label {lab} in {q}')
            if sid in label_map and label_map[sid]!=lab:raise RuntimeError(f'Inconsistent historical label: {sid}')
            label_map[sid]=lab
        predicted[int(job.job_id)]=set(y)
    if len(label_map)!=84 or sum(y==0 for y in label_map.values())!=39 or sum(y==1 for y in label_map.values())!=45:
        raise RuntimeError(f'Historical Moscow participant counts incorrect: {len(label_map)}')
    rows=[]
    channels='F7,F3,F4,F8,T7,C3,Cz,C4,T8,P7,P3,Pz,P4,P8,O1,O2'
    for sid,label in sorted(label_map.items()):
        group='HC' if label==0 else 'SZ'
        prefix='MOSCOW_'+group+'_'
        if not sid.startswith(prefix):raise RuntimeError(f'Moscow naming does not match class: {sid}')
        stem=sid[len(prefix):]
        d=source/'EXTERNAL_R09_INPUTS'/('MOSCOW_'+group)
        if not d.is_dir():
            # Original archives/files may live on a different mounted Drive.
            # This is read-only and must never copy large EEG files to ASEEG.
            configured=cfg.get('moscow_source_root','')
            if configured:
                candidate=Path(configured)/group
                if candidate.is_dir():d=candidate
        if not d.is_dir():
            raise FileNotFoundError(f'Moscow source files not found in {d}. Set moscow_source_root in R11 runtime config to the folder containing HC and SZ; raw files are never copied.')
        matches=[f for f in d.rglob('*') if f.is_file() and f.stem==stem and f.suffix.lower() in {'.eea','.txt','.csv','.asc'}]
        if len(matches)!=1:raise RuntimeError(f'Exact Moscow source match for {sid}: expected 1, found {len(matches)} in {d}')
        rows.append({'dataset_id':'MOSCOW_SZ','participant_id':sid,'diagnosis':group,'sex':'','site':'MOSCOW','filepath':str(matches[0]),'sfreq':'128','channels':channels,'unit':'uV','input_layout':'flat_channels_concat','source_identifier':'MSU Moscow recorded 16x7680 ASCII; anatomical electrode order UNVERIFIED'})
    pp=pd.DataFrame({'participant_id':sorted(label_map),'diagnosis':['HC' if label_map[k]==0 else 'SZ' for k in sorted(label_map)], 'sex':['']*84})
    # Check every R09 test fold, not merely first six.
    for job in jobs.itertuples():
        rep=int(job.repeat); fold=int(job.fold)
        strat=pp.diagnosis
        skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=110000+rep)
        expected=set(pp.iloc[list(skf.split(pp,strat))[fold-1][1]].participant_id)
        if expected!=predicted[int(job.job_id)]:
            raise RuntimeError(f'R09 test fold mismatch job {job.job_id}; refuse metadata replacement')
    origcfg=out/'00_CONFIG/R09_VERIFIED_READ_ONLY_VIEW.json'
    if not origcfg.is_file():
        possibles=[r09/'00_CONFIG/R09_CONFIG_SOURCE_ASEEG_OUTPUT_ASEEG2.json',r09/'00_CONFIG/R09_CONFIG_INTEGRATED.json']
        origcfg=next((f for f in possibles if f.is_file()),None)
        if origcfg is None:raise FileNotFoundError('Cannot find original R09 config')
    old=json.loads(origcfg.read_text())
    original_manifest=Path(old['raw_manifest_csv']);original_registry=Path(old['registry_csv'])
    if not original_manifest.is_file() or not original_registry.is_file():
        raise FileNotFoundError('Original R09 legacy metadata not found; nothing changed')
    oldman=pd.read_csv(original_manifest,dtype=str).fillna('')
    oldreg=pd.read_csv(original_registry,dtype=str).fillna('')
    oldman=oldman[oldman.dataset_id.ne('MOSCOW_SZ')].copy()
    added=pd.DataFrame(rows).reindex(columns=oldman.columns,fill_value='')
    combined=pd.concat([oldman,added],ignore_index=True)
    counts=combined.drop_duplicates(['dataset_id','participant_id']).groupby('dataset_id').size().to_dict()
    expected={'ASEEG_EC':101,'ASEEG_EO':97,'ADFTD_BINARY':65,'WARSAW_SZ':28,'MOSCOW_SZ':84}
    if any(counts.get(key)!=value for key,value in expected.items()):raise RuntimeError(f'Incorrect repaired manifest cohort counts: {counts}')
    if 'MOSCOW_SZ' not in set(oldreg.dataset_id):raise RuntimeError('Registry has no Moscow entry')
    oldreg.loc[oldreg.dataset_id=='MOSCOW_SZ','active']='true'
    oldreg.loc[oldreg.dataset_id=='MOSCOW_SZ','channel_verified']='false'  # Cannot assert anatomical verification
    folder=out/'00_RECOVERY';folder.mkdir(parents=True,exist_ok=True)
    repaired_manifest=folder/'participants_manifest_WITH_MOSCOW.csv'
    repaired_registry=folder/'datasets_registry_WITH_MOSCOW.csv'
    repaired_config=out/'00_CONFIG/R09_REPAIRED_READ_ONLY_VIEW.json'
    # Write only R11-owned files.
    combined.to_csv(repaired_manifest,index=False)
    oldreg.to_csv(repaired_registry,index=False)
    view=dict(old)
    view.update(registry_csv=str(repaired_registry),raw_manifest_csv=str(repaired_manifest),output_root=str(r09))
    view['cache_input_roots']=list(dict.fromkeys([str(r09/'00_HARMONIZED')]+list(view.get('cache_input_roots',[]))))
    repaired_config.write_text(json.dumps(view,indent=2,ensure_ascii=False))
    # Validate harmonized data are actually available for Moscow.
    channel_key='C16_'+hashlib.sha256(channels.encode()).hexdigest()[:10]
    probe_sid=rows[0]['participant_id']
    candidate=r09/'00_HARMONIZED/MOSCOW_SZ'/channel_key/'subjects'/(probe_sid+'.npz')
    if not candidate.is_file():
        raise FileNotFoundError(f'Moscow harmonized cache absent for {probe_sid}: {candidate}; do not rerun 150 jobs')
    marker={'status':'PASS','moscow_n':84,'moscow_hc':39,'moscow_sz':45,'historical_test_folds_verified':150,'registry_sha256':sha(repaired_registry),'manifest_sha256':sha(repaired_manifest),'r09_reference_predictions_unchanged':True,'montage_independently_verified':False}
    (folder/'MOSCOW_METADATA_CHECK.json').write_text(json.dumps(marker,indent=2))
    cfg['r09_config_override']=str(repaired_config)
    Path(a.config).write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    print('R11 MOSCOW REPAIR PASS: 84 participants, 150 exact test folds, original R09 unchanged')
    print('Only R11-owned override installed:',repaired_config)
    print('Run missing baseline jobs 751--900 only.')

if __name__=='__main__':main()
