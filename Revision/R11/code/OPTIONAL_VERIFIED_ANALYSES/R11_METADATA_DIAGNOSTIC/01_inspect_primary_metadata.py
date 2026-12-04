#!/usr/bin/env python3
"""Read-only metadata & Matlab structure inspection for R11 external holdout.
DOES NOT write any labels, select any EEG, modify verified flags or score a model.
Inputs and archives stay in their original locations. Only small diagnostics output to ASEEG2.
"""
import argparse, json, re, zipfile, io, traceback
from pathlib import Path
import pandas as pd
from collections import Counter

DEFAULT_OUT='/content/drive/.shortcut-targets-by-id/1KxPf76AequWGEd2x_j1_C228irT5QNwR/ASEEG2/Revision/CLINICAL_EEG_REVISION_RESULTS/R11_NEW_EXTERNAL_HOLDOUT'

def write_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str))

def numeric_subject(s):
    m=re.search(r'(?:^|__|/)subject_(\d+)(?:$|__|/)',str(s),re.I)
    return int(m.group(1)) if m else None

def schema(x,depth=0):
    import numpy as np
    if depth>=4: return {'type':type(x).__name__,'depth_limit':True}
    if isinstance(x,dict):
        return {'type':'struct/dict','fields':{str(k):schema(v,depth+1) for k,v in list(x.items())[:40]}}
    if isinstance(x,(list,tuple)):
        return {'type':type(x).__name__,'length':len(x),'examples':[schema(v,depth+1) for v in x[:2]]}
    if isinstance(x,np.ndarray):
        d={'type':'ndarray','shape':list(x.shape),'dtype':str(x.dtype)}
        if x.dtype.names:d['fields']=[str(q) for q in x.dtype.names]
        if x.dtype==object and x.size:
            try:d['first_item_schema']=schema(x.flat[0],depth+1)
            except Exception:pass
        return d
    if hasattr(x,'_fieldnames'):
        return {'type':'mat_struct','fields':{str(q):schema(getattr(x,q),depth+1) for q in x._fieldnames[:40]}}
    if isinstance(x,(str,int,float,bool)) or x is None:
        return {'type':type(x).__name__,'value':str(x)[:65] if isinstance(x,str) else None}
    return {'type':type(x).__name__}

def first_col(df, keywords):
    for key in keywords:
        for name in df.columns:
            if str(name).strip().lower()==key: return name
    return None

def inspect_aszed(inv, stage, out):
    df=inv.copy()
    df['subject_number']=df.participant_id.map(numeric_subject)
    df['subset']=df.source_path.astype(str).str.extract(r'/(subset_\d+)/',expand=False)
    df['session']=df.source_path.astype(str).str.extract(r'/subject_\d+/(\d+)/',expand=False)
    df['phase']=df.file_name.astype(str).str.extract(r'Phase\s*(\d+)',flags=re.I,expand=False)
    subj=df[['participant_id','subject_number','subset']].drop_duplicates()
    duplicates=subj.groupby('subject_number').filter(lambda g: len(g)>1).sort_values(['subject_number','subset'])
    dup_path=out/'ASZED_CROSS_SUBSET_COLLISIONS.csv'
    duplicates.to_csv(dup_path,index=False)
    n_number=int(df.subject_number.nunique())
    n_folder=int(df.participant_id.nunique())
    # These are candidate numeric links, NOT verified participant identity.
    candidates=df.groupby('subject_number',dropna=False).agg(
        recording_files=('recording_id','count'),
        distinct_folder_ids=('participant_id','nunique'),
        subsets=('subset',lambda s:','.join(sorted(set(str(q) for q in s.dropna())))),
        phase_names=('phase',lambda s:','.join(sorted(set(str(q) for q in s.dropna())))),
        session_names=('session',lambda s:','.join(sorted(set(str(q) for q in s.dropna())))),
        available_sfreqs=('sfreq',lambda s:','.join(sorted(set(str(q) for q in s.dropna())))),
    ).reset_index().sort_values('subject_number')
    candidates.to_csv(out/'ASZED_SUBJECT_NUMBER_AUDIT.csv',index=False)
    x={
        'observed_edf_files':len(df),'folder_based_participants':n_folder,
        'distinct_numeric_subject_values':n_number,
        'numeric_ids_appearing_in_more_than_one_subset':int(duplicates.subject_number.nunique()),
        'source_spreadsheet_found':False,
        'metadata_link_verified':False,
        'IMPORTANT':'Never treat folder_id duplicates as separate participants; source metadata crosswalk still required. No diagnosis/phase is inferred.',
        'edfs_with_recognized_10_20_channels':int(df.channels.fillna('').astype(str).str.len().gt(0).sum()),
        'sampling_frequencies':df.sfreq.value_counts(dropna=False).to_dict(),
    }
    metapaths=list(stage.rglob('ASZED_SpreadSheet.csv')) if stage.is_dir() else []
    # Case insensitive fallback
    if not metapaths and stage.is_dir():
        metapaths=[p for p in stage.rglob('*.csv') if 'spreadsheet' in p.name.lower() and p.name.lower().startswith('aszed')]
    x['spreadsheet_candidates']=[str(p) for p in metapaths]
    for i,p in enumerate(metapaths[:3]):
        try:
            src=pd.read_csv(p,dtype=str,sep=None,engine='python',encoding='utf-8-sig').fillna('')
        except Exception as e:
            x[f'metadata_read_error_{i}']=str(e);continue
        prefix=f'ASZED_PRIMARY_METADATA_{i+1}'
        x['source_spreadsheet_found']=True
        x[f'{prefix}_columns']=[str(q) for q in src.columns]
        x[f'{prefix}_rows']=len(src)
        src.head(40).to_csv(out/f'{prefix}_FIRST_40.csv',index=False)
        idcol=first_col(src,['sn','subject','subject_id','participant_id','id','subject_number'])
        labelcol=first_col(src,['category','diagnosis','group','class','label','status'])
        x[f'{prefix}_candidate_id_column']=str(idcol)
        x[f'{prefix}_candidate_label_column']=str(labelcol)
        if labelcol:
            x[f'{prefix}_raw_label_categories']=src[labelcol].value_counts(dropna=False).head(40).to_dict()
        if idcol:
            raw=src[idcol].astype(str).str.strip()
            parsed=raw.str.extract(r'(?i)(?:subject[_-]?)?(\d+)\s*$',expand=False)
            joined=src.copy()
            joined.insert(0,'source_row_number',range(1,len(joined)+1))
            joined.insert(1,'numeric_id_candidate_UNVERIFIED',parsed)
            joined['id_appears_in_EDF_paths_UNVERIFIED']=parsed.map(lambda v: False if pd.isna(v) else int(v) in set(df.subject_number.dropna().astype(int)))
            joined.to_csv(out/f'{prefix}_JOIN_CANDIDATES_UNVERIFIED.csv',index=False)
            x[f'{prefix}_n_parsable_ids']=int(parsed.notna().sum())
            x[f'{prefix}_n_matching_numeric_EDF_ids']=int(joined['id_appears_in_EDF_paths_UNVERIFIED'].sum())
            x[f'{prefix}_duplicate_source_ids']=int(parsed.dropna().duplicated().sum())
        # no writes to existing labels CSV!
    # Safely inspect only a couple of sidecars for FIELD SCHEMA, not clinical values
    gnrs=[]
    if stage.is_dir():
        for path in stage.rglob('*.gnr'):
            gnrs.append(path)
            if len(gnrs)==4: break
    gnrsinfo=[]
    for p in gnrs:
        try:
            b=p.read_bytes()[:5000]
            s=b.decode('utf-8',errors='replace')
            gnrsinfo.append({'path':str(p.relative_to(stage)),'size_bytes':p.stat().st_size,'first_1000_chars':s[:1000]})
        except Exception as e: gnrsinfo.append({'path':str(p),'error':str(e)})
    write_json(out/'ASZED_GNR_SIDECAR_SAMPLES.json',gnrsinfo)
    write_json(out/'ASZED_STRUCTURE_SUMMARY.json',x)
    print('[ASZED]',x)

def inspect_adfsu(inv, stage, out):
    source=inv.source_path.fillna('').astype(str)
    clinical=inv[source.str.contains(r'preproctrials\d+\.mat$',case=False,regex=True)].copy()
    nbt=inv[source.str.contains(r'NBTcleanDemoset',case=False,regex=False)].copy()
    clinical.to_csv(out/'ADFSU_23_PREPROCTRIALS_INVENTORY.csv',index=False)
    nbt[['source_path','file_name','input_layout','warning']].to_csv(out/'ADFSU_NBT_DEMO_EXCLUDE.csv',index=False)
    x={'all_mat_files':len(inv), 'candidate_clinical_preproctrials_files':len(clinical),
       'non_clinical_nbt_demo_files':len(nbt),'preproctrials_file_names':clinical.file_name.tolist(),
       'CAUTION':'Clinical 12 AD/11 HC reported in source; do not guess which file belongs to which group. NBT demo recordings are a distinct dataset; exclude from AD/HC scorer.'}
    schemata=[]
    try:
        from scipy.io import loadmat
    except Exception as e:
        x['missing_scipy']=str(e)
    else:
        positions=[0,1,11,12,22]
        for q in positions:
            if q>=len(clinical):continue
            r=clinical.iloc[q];p=Path(str(r.filepath))
            if not p.is_file():
                schemata.append({'file':str(p),'error':'file not found on this runtime'});continue
            try:
                obj=loadmat(str(p),squeeze_me=True,struct_as_record=False)
                fields={k:schema(v) for k,v in obj.items() if not k.startswith('__')}
                schemata.append({'file':str(p),'fields':fields})
            except Exception as e:
                schemata.append({'file':str(p),'error':str(e)})
    write_json(out/'ADFSU_MAT_SCHEMAS_5_SAMPLES.json',schemata)
    write_json(out/'ADFSU_STRUCTURE_SUMMARY.json',x)
    print('[ADFSU]',x)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-root',default=DEFAULT_OUT)
    p.add_argument('--config',default='')
    a=p.parse_args()
    base=Path(a.output_root)
    if a.config:
        cfg=json.loads(Path(a.config).read_text())
    else:
        cfgpath=base/'00_CONFIG/EXTERNAL_CONFIG_RUNTIME.json'
        if not cfgpath.is_file():raise FileNotFoundError(cfgpath)
        cfg=json.loads(cfgpath.read_text())
    stage=Path(cfg['staged_input_root'])
    out=base/'01_DATA_AUDIT'/'_NEXT_STEP_DIAGNOSTIC'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'RUN_LOG.txt').open('w',encoding='utf-8') as log:
        for ds in ['ASZED_153','ADFSU']:
            inventory=base/'01_DATA_AUDIT'/ds/'RECORDINGS_INVENTORY.csv'
            if not inventory.is_file():
                msg=f'MISSING: {inventory}'
                print(msg);log.write(msg+'\n');continue
            df=pd.read_csv(inventory,low_memory=False)
            try:
                if ds=='ASZED_153':inspect_aszed(df,stage/ds,out)
                else:inspect_adfsu(df,stage/ds,out)
                log.write(f'{ds}: inspection completed, no original CSVs changed\n')
            except Exception as e:
                msg=f'{ds}: FAILED {e}'
                print(msg);log.write(msg+'\n'+traceback.format_exc()+'\n')
    export=base/'R11_PRIMARY_METADATA_DIAGNOSTIC_FOR_REVIEW.zip'
    with zipfile.ZipFile(export,'w',zipfile.ZIP_DEFLATED) as z:
        for file in out.glob('*'):
            if file.is_file():z.write(file,arcname=file.name)
    print('\nDIAGNOSTIC ZIP:',export)
    print('NO EXTERNAL SCORING WAS RUN. NO ORIGINAL LABELS, SELECTION, OR CONFIG WAS MODIFIED.')

if __name__=='__main__':main()
