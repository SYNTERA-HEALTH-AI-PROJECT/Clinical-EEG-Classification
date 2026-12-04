#!/usr/bin/env python3
"""R11 V4: robust, participant-level new-cohort EEG experiments.
Data input is strictly read-only. No source files are copied under ASEEG.
Missing source labels/montage -> BLOCKED report, NOT fabricated outputs.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, sys, time, traceback, subprocess
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

CH19=['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']

def jsonwrite(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str),encoding='utf8');os.replace(tmp,p)

def log(out,msg):
    msg=f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(msg,flush=True);p=Path(out)/'LOGS/live_progress.log';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:f.write(msg+'\n')

def sha(s):return hashlib.sha256(str(s).encode()).hexdigest()[:10]

def signal_name(s):
    """Only map explicit 10-20 labels (possibly with standard EEG/ref affixes), never channel index."""
    s=str(s).strip().replace('–','-').replace('−','-')
    # The Contec EDF supplies EXPLICIT electrode names with a numeric annotation,
    # e.g. Fp1[1], Cz[19], T3[13]. Remove only the annotation, not a channel label.
    s=re.sub(r'\[(?:[1-9][0-9]*)\]$', '', s)
    s=re.sub(r'(?i)^eeg[\s:_-]*','',s);s=re.sub(r'(?i)[\s_-]*(ref|avg|le|a1|a2|m1|m2)$','',s)
    s=re.sub(r'(?i)[\s_-]*[a-z0-9]+-ref$','',s)
    # T3/T4/T5/T6 are older nomenclature for T7/T8/P7/P8
    aliases={'t3':'T7','t4':'T8','t5':'P7','t6':'P8'}
    if s.lower() in aliases:return aliases[s.lower()]
    return {x.lower():x for x in CH19}.get(s.lower())

def ensure_paths(cfg):
    o=Path(cfg['output_root']);(o/'AUDIT').mkdir(parents=True,exist_ok=True)
    if 'ASEEG2' not in o.parts:
        # Need not enforce specific Drive layout when used in synthetic tests/local runs
        log(o,'NOTE: output_root not named ASEEG2; review output location before heavy runs')
    return o

def find_inputs(cfg,dataset):
    roots=cfg.get('extracted_input_roots',[])
    specific=cfg.get('aszed_root' if dataset=='ASZED_153' else 'adfsu_root','')
    if specific:roots=[specific]+list(roots)
    roots=[Path(s) for s in roots if s]
    sources=[]
    for rt in roots:
        if not rt.is_dir():continue
        if dataset=='ASZED_153':
            sources.extend(rt.rglob('ASZED_SpreadSheet.csv'))
        else:
            sources.extend(rt.rglob('preproctrials??.mat'))
    return sorted(set(x.resolve() for x in sources))

def source_sheet(cfg,o):
    found=find_inputs(cfg,'ASZED_153')
    if not found:return None,'ASZED_SpreadSheet.csv not found under extracted_input_roots'
    if len(found)!=1:return None,f'{len(found)} ASZED spreadsheets found; no arbitrary selection permitted'
    s=pd.read_csv(found[0],dtype=str).fillna('')
    if not {'sn','category'}.issubset(s):return None,'Original ASZED CSV lacks sn and category columns'
    s['numeric_subject']=s.sn.str.extract(r'(?i)^subject_0*(\d+)$')[0]
    if s.numeric_subject.isna().any() or s.numeric_subject.duplicated().any():return None,'Duplicate or missing ASZED subject numbers'
    if len(s)!=153 or s.category.value_counts().to_dict()!={'Control':77,'Patient':76}:
        return None,'Official source spreadsheet counts do not match expected 77 HC and 76 SZ'
    s['diagnosis']=s.category.map({'Patient':'SZ','Control':'HC'})
    s['subject_id']='ASZED_'+s.numeric_subject.astype(int).astype(str).str.zfill(3)
    s.to_csv(o/'AUDIT/ASZED_SOURCE_LABELS.csv',index=False)
    return s,str(found[0])

def find_aszed_edfs(sheet_path,phase):
    root=Path(sheet_path).parent
    # The full extracted dataset typically lives under same archive dir as spreadsheet.
    matches={};all_edf=0
    for p in root.rglob('*.edf'):
        all_edf+=1
        if p.name.lower()!=phase.lower():continue
        m=re.search(r'(?i)/(?:subject)_([0-9]+)(?:/|$)',p.as_posix())
        if not m:continue
        number=int(m.group(1));matches.setdefault(number,[]).append(p)
    return matches,all_edf

def get_aszed_candidates(cfg,o):
    s,src=source_sheet(cfg,o)
    if s is None:return [],{'status':'BLOCKED_SOURCE','reason':src}
    bynum,all_edfs=find_aszed_edfs(src,cfg.get('aszed_phase','Phase 1.edf'))
    out=[];dupes=[];missing=[];patient_count=Counter()
    for row in s.itertuples():
        num=int(row.numeric_subject);options=sorted(bynum.get(num,[]),key=str)
        if not options:missing.append(num);continue
        if len(options)>1:dupes.append({'subject':num,'n_files':len(options),'paths':[str(x) for x in options]})
        # deterministic path selection, never dependent on label/model performance
        sel=options[0]
        out.append({'participant_id':row.subject_id,'numeric_id':num,'diagnosis':row.diagnosis,'source_filepath':str(sel),
                    'sex':str(getattr(row,'gender','')),'node':str(getattr(row,'node','')),
                    'source_spreadsheet':src,'phase':cfg.get('aszed_phase','Phase 1.edf'),
                    'source_subset': next((t for t in sel.parts if t.startswith('subset_')),'')})
        patient_count[row.diagnosis]+=1
    pd.DataFrame(out).to_csv(o/'AUDIT/ASZED_CANDIDATE_RECORDINGS.csv',index=False)
    jsonwrite(o/'AUDIT/ASZED_DUPLICATE_PATHS.json',dupes)
    return out,{'status':'SOURCE_LABELS_VERIFIED','source':src,'n_original_spreadsheet':len(s),'n_candidates':len(out),
                'n_edfs_in_archive':all_edfs,'source_labels':s.diagnosis.value_counts().to_dict(),'selected_counts':dict(patient_count),
                'missing_subject_numbers':missing,'multiple_paths_for_one_subject':len(dupes),'phase':cfg.get('aszed_phase','Phase 1.edf'),
                'phase_semantics':'UNKNOWN - fixed phase only; do not describe as eyes-open/closed without study documentation'}

def adfsu_sources(cfg,o):
    files=find_inputs(cfg,'ADFSU');indexed={};duplicates=[]
    for p in files:
        m=re.fullmatch(r'(?i)preproctrials(\d{2})\.mat',p.name)
        if not m:continue
        k=int(m.group(1))
        if k in indexed and indexed[k]!=p:duplicates.append((str(indexed[k]),str(p)))
        indexed.setdefault(k,p)
    counts={'n_preproctrials':len(indexed),'indices':sorted(indexed),'duplicate_indices':duplicates,
            'excluded_files':'NBTcleanDemoset files are not AD/HC; only preproctrials??.mat used'}
    keys=sorted(indexed)
    if keys!=list(range(1,24)) or duplicates:return [],{'status':'BLOCKED_SOURCE','reason':'23 unique preproctrials01..23 files required',**counts}
    rows=[{'participant_id':f'preproctrials{i:02d}','file_number':i,'source_filepath':str(indexed[i])} for i in keys]
    pd.DataFrame(rows).to_csv(o/'AUDIT/ADFSU_SOURCE_FILES.csv',index=False)
    # Keep template exactly one file per participant; never label by index.
    template=o/'AUDIT/ADFSU_LABELS_EDIT_ME.csv'
    if not template.exists():pd.DataFrame([dict(participant_id=r['participant_id'],diagnosis='',source_reference='') for r in rows]).to_csv(template,index=False)
    label_file=cfg.get('adfsu_labels_csv','') or str(template)
    if not Path(label_file).is_file():
        return rows,{'status':'BLOCKED_LABELS','reason':'Verified 23-file participant-to-diagnosis mapping absent; do not infer AD/HC from 01..23 numbering',**counts,'template':str(template)}
    l=pd.read_csv(label_file,dtype=str).fillna('')
    if not {'participant_id','diagnosis','source_reference'}.issubset(l):return rows,{'status':'BLOCKED_LABELS','reason':'Label CSV missing participant_id/diagnosis/source_reference',**counts}
    label_counts=l.diagnosis.value_counts().to_dict()
    ids=[r['participant_id'] for r in rows]
    valid=len(l)==23 and not l.participant_id.duplicated().any() and set(l.participant_id)==set(ids) and label_counts=={'AD':12,'HC':11} and l.source_reference.astype(str).str.strip().ne('').all()
    if not valid:return rows,{'status':'BLOCKED_LABELS','reason':'Labels cannot be verified: require 23 unique exact matching IDs, 12 AD + 11 HC, and source reference per ID', 'observed_counts':label_counts,**counts}
    label=l.set_index('participant_id').diagnosis.to_dict()
    for r in rows:r['diagnosis']=label[r['participant_id']]
    return rows,{'status':'SOURCE_LABELS_VERIFIED','n_subjects':23,'label_counts':label_counts,**counts,'label_csv':str(label_file)}

def read_fieldtrip_header(path):
    from scipy.io import loadmat
    d=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=['data'])['data']
    sf=float(np.asarray(d.fsample).squeeze());names=[str(q).strip() for q in np.asarray(d.label,dtype=object).ravel()]
    tr=np.asarray(d.trial)
    # FieldTrip may contain one matrix, or an object array of [C,T] trials.
    if tr.ndim==2 and tr.shape[0]==len(names) and np.issubdtype(tr.dtype,np.number):
        trials=[np.asarray(tr,dtype=np.float32)]
    elif tr.ndim==3 and tr.shape[1]==len(names) and np.issubdtype(tr.dtype,np.number):
        trials=[np.asarray(v,dtype=np.float32) for v in tr]
    else:
        trials=[np.asarray(v,dtype=np.float32) for v in tr.ravel()]
    if not trials or any(q.ndim!=2 or q.shape[0]!=len(names) for q in trials):raise RuntimeError('FieldTrip trial channel dimension inconsistent')
    if not 30<=sf<=2000:raise RuntimeError('Invalid fsample')
    return sf,names,trials

def inspect_headers(cfg,o,ds,records):
    import mne
    manual={str(k).lower():signal_name(v) for k,v in cfg.get('aszed_explicit_channel_map',{}).items()}
    usable=[];report=[];sets=[]
    for i,r in enumerate(records,1):
        rec=dict(r)
        try:
            if ds=='ASZED_153':
                raw=mne.io.read_raw_edf(r['source_filepath'],preload=False,verbose='ERROR')
                sf=float(raw.info['sfreq']);names=list(raw.ch_names)
            else:
                sf,names,_=read_fieldtrip_header(r['source_filepath'])
            mapped=[manual.get(s.lower(),signal_name(s)) for s in names]
            correct={n:j for j,n in enumerate(mapped) if n in CH19}
            if len(correct)<8 or len(correct)!=len([n for n in mapped if n in CH19]):
                reason=f'Montage ambiguous: matched {len(correct)} unique 10-20 electrodes out of {len(names)}'
                rec['reason']=reason;report.append({**r,'sfreq':sf,'raw_channels':'|'.join(names),'canonical_channels':'|'.join(n for n in mapped if n),'eligible':False,'reason':reason});continue
            rec.update(sfreq=sf,index=correct,canonical_channels=[n for n in CH19 if n in correct])
            sets.append(set(correct));usable.append(rec)
            report.append({**r,'sfreq':sf,'raw_channels':'|'.join(names),'canonical_channels':'|'.join(n for n in mapped if n),'eligible':True,'reason':''})
        except Exception as e:
            report.append({**r,'eligible':False,'reason':type(e).__name__+': '+str(e)[:300]})
        if i==1 or i%20==0 or i==len(records):log(o,f'{ds} header check {i}/{len(records)}')
    pd.DataFrame(report).to_csv(o/'AUDIT'/f'{ds}_CHANNEL_HEADER_AUDIT.csv',index=False)
    common=[c for c in CH19 if sets and all(c in s for s in sets)]
    return usable,common,report

def windowize(data,sfreq,target=128,max_windows=128):
    """Resample each trial before constructing nonoverlapping windows, no windows spanning trials."""
    from scipy.signal import resample_poly
    from fractions import Fraction
    if data.ndim!=2:raise ValueError('Expected EEG continuous [channels,time]')
    factor=Fraction(target/sfreq).limit_denominator(5000)
    a=resample_poly(data.astype('float32'),factor.numerator,factor.denominator,axis=-1)
    t=(a.shape[1]//target)*target
    if not t:return np.empty((0,len(data),target),dtype='float32')
    a=a[:,:t].reshape(len(data),t//target,target).transpose(1,0,2)
    if len(a)>max_windows:a=a[np.linspace(0,len(a)-1,max_windows).astype(int)]
    return np.asarray(a,dtype='float32')

def make_cache(cfg,o,ds,records,common):
    import mne
    base=o/'PREPARED'/ds;base.mkdir(parents=True,exist_ok=True)
    created=[];fail=[];upper=int(cfg['max_windows_per_participant']);minimum=int(cfg['min_windows_per_participant'])
    for i,r in enumerate(records,1):
        name=r['participant_id'];dst=base/(name+'.npz')
        try:
            srcfile=Path(r['source_filepath'])
            source_fingerprint=sha(str(srcfile.resolve())+'|'+str(srcfile.stat().st_size)+'|'+str(srcfile.stat().st_mtime_ns)+'|'+str(cfg.get('aszed_phase'))+'|'+str(upper))
            if dst.is_file():
                with np.load(dst,allow_pickle=False) as z:
                    xshape=z['X'].shape;old=list(z['channels'].astype(str))
                    old_fp=str(z['source_fingerprint'].item()) if 'source_fingerprint' in z.files else ''
                if old==common and old_fp==source_fingerprint and len(xshape)==3 and xshape[1:]==(len(common),128) and xshape[0]>=minimum:
                    created.append({**{k:v for k,v in r.items() if k not in ('index','canonical_channels')},'cache_path':str(dst),'n_windows':xshape[0],'channels':','.join(common)});continue
            inds=[r['index'][c] for c in common]
            if ds=='ASZED_153':
                raw=mne.io.read_raw_edf(r['source_filepath'],preload=False,verbose='ERROR')
                # MNE raw EDF is in V; convert to uV for consistency with older pipeline; train-only z-score later.
                dat=raw.get_data(picks=inds)*1e6
                X=windowize(dat,r['sfreq'],128,upper)
            else:
                fs,names,trials=read_fieldtrip_header(r['source_filepath'])
                # AFAVA physical unit absent from present diagnostic; use native numbers.
                # Train-only channel z-score makes global multiplicative units non-influential.
                banks=[]
                for trial in trials:
                    b=windowize(trial[inds],fs,128,min(upper,32))
                    if len(b):banks.append(b)
                if not banks:raise RuntimeError('No valid FieldTrip trial windows')
                X=np.concatenate(banks,axis=0)
                if len(X)>upper:X=X[np.linspace(0,len(X)-1,upper).astype(int)]
            if len(X)<minimum:raise RuntimeError(f'Only {len(X)} valid windows, minimum {minimum}')
            if not np.isfinite(X).all():raise RuntimeError('Nonfinite signal samples')
            tmp=dst.with_name(dst.stem+'.partial.npz');np.savez_compressed(tmp,X=X,channels=np.array(common),sfreq=128,source_fingerprint=source_fingerprint)
            os.replace(tmp,dst)
            created.append({**{k:v for k,v in r.items() if k not in ('index','canonical_channels')},'cache_path':str(dst),'n_windows':len(X),'channels':','.join(common)})
        except Exception as e:
            fail.append({'participant_id':name,'reason':repr(e)})
        if i%10==0 or i==len(records):log(o,f'{ds} EEG cache {i}/{len(records)} ready={len(created)} failed={len(fail)}')
    pd.DataFrame(fail).to_csv(o/'AUDIT'/f'{ds}_CACHE_ERRORS.csv',index=False)
    if created:pd.DataFrame(created).to_csv(base/'MANIFEST.csv',index=False)
    return created,fail

def signal_integrity_audit(cfg,o,ds,records):
    """Check standardized, unnormalized 1-s cache windows for exact cross-subject reuse.

    This can identify exact clone windows, not all signal-reuse or near-duplicate cases.
    It does not write to or modify any underlying EEG signal files.
    """
    from collections import defaultdict
    owner={};cross=[];duplicates_per_participant=defaultdict(set)
    count=0
    for record in records:
        pid=record['participant_id']
        with np.load(record['cache_path'], allow_pickle=False) as f:
            X=f['X']
        for j,window in enumerate(X):
            count+=1
            digest=hashlib.sha256(np.ascontiguousarray(window).tobytes()).hexdigest()
            if digest in owner and owner[digest][0]!=pid:
                first,first_j=owner[digest]
                cross.append({'first_participant':first,'first_window':first_j,
                              'other_participant':pid,'other_window':j,
                              'window_sha256':digest})
                duplicates_per_participant[first].add(pid)
                duplicates_per_participant[pid].add(first)
            else:
                owner.setdefault(digest,(pid,j))
    pd.DataFrame(cross,columns=['first_participant','first_window','other_participant','other_window','window_sha256']).to_csv(
        o/'AUDIT'/f'{ds}_CROSS_SUBJECT_EXACT_DUPLICATE_WINDOWS.csv',index=False)
    summary={'status':'PASS_NO_EXACT_CROSS_SUBJECT_REUSE' if not cross else 'FAILED_CROSS_SUBJECT_REUSE',
             'n_subjects_checked':len(records),'n_windows_hashed':count,
             'n_exact_duplicated_cross_subject_windows':len(cross),
             'n_subjects_involved':len(duplicates_per_participant),
             'n_subject_pairs_detected':len({tuple(sorted((p,q))) for p,qs in duplicates_per_participant.items() for q in qs}),
             'warning':'An exact-window hash check does not prove absence of near-duplicate or differently processed reused signals.'}
    jsonwrite(o/'AUDIT'/f'{ds}_SIGNAL_INTEGRITY.json',summary)
    return summary


def process_one(cfg,ds):
    o=ensure_paths(cfg)
    try:
        if ds=='ASZED_153':records,status=get_aszed_candidates(cfg,o)
        else:records,status=adfsu_sources(cfg,o)
        jsonwrite(o/'AUDIT'/f'{ds}_SOURCE_STATUS.json',status)
        if not records:
            jsonwrite(o/'AUDIT'/f'{ds}_PREPARE_STATUS.json',status)
            return status
        if ds=='ADFSU' and status['status']!='SOURCE_LABELS_VERIFIED':
            # Still audit raw FieldTrip headers so the user gets useful diagnostic evidence.
            usable,common,report=inspect_headers(cfg,o,ds,records)
            status.update({'n_header_eligible':len(usable),'common_verified_channels':common,
                           'header_audit':str(o/'AUDIT'/f'{ds}_CHANNEL_HEADER_AUDIT.csv')})
            jsonwrite(o/'AUDIT'/f'{ds}_PREPARE_STATUS.json',status)
            return status
        usable,common,report=inspect_headers(cfg,o,ds,records)
        if len(common)<8:
            # no crash; concise report for user
            result={'status':'BLOCKED_MONTAGE','reason':f'Only {len(common)} electrodes common to all {len(usable)} header-compatible participants; minimum 8',
                    'n_source':len(records),'n_header_eligible':len(usable),'common_channels':common,'report':str(o/'AUDIT'/f'{ds}_CHANNEL_HEADER_AUDIT.csv')}
            jsonwrite(o/'AUDIT'/f'{ds}_PREPARE_STATUS.json',result);return result
        if ds=='ASZED_153':
            # Flag source-device confound, but training on usable subset remains explicitly exploratory.
            source_group=pd.DataFrame([{'diagnosis':r['diagnosis'],'sfreq':r['sfreq'],'node':r.get('node',''),'source_subset':r.get('source_subset','')} for r in usable])
            pd.crosstab(source_group.sfreq,source_group.diagnosis).to_csv(o/'AUDIT/ASZED_SFREQ_BY_DIAGNOSIS.csv')
            pd.crosstab(source_group.source_subset,source_group.diagnosis).to_csv(o/'AUDIT/ASZED_SUBSET_BY_DIAGNOSIS.csv')
        created,fail=make_cache(cfg,o,ds,usable,common)
        counts=Counter(r['diagnosis'] for r in created)
        integrity=signal_integrity_audit(cfg,o,ds,created) if created else {'status':'NO_PREPARED_WINDOWS'}
        status={'status':'BLOCKED_SIGNAL_DUPLICATES' if integrity['status']=='FAILED_CROSS_SUBJECT_REUSE' else 'READY_EXPLORATORY' if len(created)>=20 and len(counts)==2 and min(counts.values())>=5 else 'BLOCKED_INSUFFICIENT_PARTICIPANTS',
                'n_original_source':len(records),'n_header_eligible':len(usable),'n_prepared':len(created),
                'class_counts':dict(counts),'n_cache_failed':len(fail),'common_channels':common,'integrity':integrity,
                'scientific_warning':'Within-cohort training only. Not untouched external evaluation. ASZED phase semantics and site/frequency confounding must be reported; ADFSU physical amplitude unit is not verified.'}
        jsonwrite(o/'AUDIT'/f'{ds}_PREPARE_STATUS.json',status)
        return status
    except Exception as e:
        status={'status':'ERROR_DIAGNOSTIC','error_type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()}
        jsonwrite(o/'AUDIT'/f'{ds}_PREPARE_STATUS.json',status);return status

def official_model(cfg,o):
    import importlib.util
    repo=Path(cfg.get('official_repo_local','/content/MTDNet_R11_V4'))
    commit=cfg.get('official_commit','d545846321331d74684a3f86e20d9e0a7bb4b20d')
    try:
        if not (repo/'.git').is_dir():
            if repo.exists():return None,{'status':'BLOCKED_OFFICIAL_MODEL','reason':f'Non-git repository folder already exists: {repo}'}
            log(o,'Cloning official MTDNet source to Colab local /content (not Drive)')
            subprocess.run(['git','clone','-q',cfg.get('official_url','https://github.com/unimib-islab/MTDNet.git'),str(repo)],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
        subprocess.run(['git','-C',str(repo),'checkout','-q',commit],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
        head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        if head!=commit:return None,{'status':'BLOCKED_OFFICIAL_MODEL','reason':'Pinned commit mismatch: '+head}
        modelfile=repo/'src/model.py'
        if not modelfile.is_file():return None,{'status':'BLOCKED_OFFICIAL_MODEL','reason':'Official model file absent: '+str(modelfile)}
        actual=hashlib.sha256(modelfile.read_bytes()).hexdigest()
        expected='429793f3f5003d45015106cf1e69e27d1b5f46ace3a87545853ede9fbd47ceb1'
        if actual!=expected:return None,{'status':'BLOCKED_OFFICIAL_MODEL','reason':'Official source SHA differs from R09 provenance','observed_sha':actual}
        if str(modelfile.parent) not in sys.path:sys.path.insert(0,str(modelfile.parent))
        from model import RNN_EEG
        return RNN_EEG,{'status':'VERIFIED','commit':commit,'model_sha256':actual}
    except Exception as e:
        return None,{'status':'BLOCKED_OFFICIAL_MODEL','reason':type(e).__name__+': '+str(e)[:400]}

def model_init(cls,channels,device):
    return cls(in_nch=channels,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).to(device)

def arrays_from_manifest(df):
    bags={}
    expect=str(df.iloc[0].channels)
    for row in df.itertuples():
        with np.load(row.cache_path,allow_pickle=False) as f:
            x=np.asarray(f['X'],dtype=np.float32);ch=','.join(f['channels'].astype(str))
        if ch!=expect or x.ndim!=3 or x.shape[1:]!=(len(expect.split(',')),128):raise RuntimeError('Prepared cache inconsistent for '+row.participant_id)
        bags[row.participant_id]=x
    return bags

def predict(model,bags,ids,labels,mu,sd,device,clip=12,batch=128):
    import torch
    model.eval();pred=[]
    with torch.no_grad():
        for sid in ids:
            x=np.clip((bags[sid]-mu[None,:,None])/sd[None,:,None],-clip,clip)
            ps=[]
            for start in range(0,len(x),batch):
                x0=torch.from_numpy(np.ascontiguousarray(x[start:start+batch],dtype=np.float32)).to(device)
                ps.extend(torch.softmax(model(x0),dim=1)[:,1].cpu().numpy().tolist())
            pred.append({'participant_id':sid,'y_true':int(labels[sid]),'prob_ad_or_sz':float(np.mean(ps)),'n_windows':len(ps)})
    return pd.DataFrame(pred)

def cv_task(cfg,ds,job_start,job_end,run_train):
    import torch
    from sklearn.model_selection import StratifiedKFold,train_test_split
    from sklearn.metrics import balanced_accuracy_score,log_loss
    import torch.nn.functional as F
    o=ensure_paths(cfg);prep=o/'AUDIT'/f'{ds}_PREPARE_STATUS.json'
    if not prep.exists():return {'status':'SKIPPED_NO_PREPARE','reason':'Run prepare first'}
    state=json.loads(prep.read_text())
    if state.get('status')!='READY_EXPLORATORY':return {'status':'SKIPPED_NOT_READY','reason':state.get('status'),'details':state.get('reason','')}
    manifest=o/'PREPARED'/ds/'MANIFEST.csv'
    if not manifest.is_file():return {'status':'SKIPPED_MANIFEST_MISSING'}
    df=pd.read_csv(manifest,dtype={'participant_id':str,'diagnosis':str})
    if len(df)!=df.participant_id.nunique():return {'status':'BLOCKED_DUPLICATE_PARTICIPANTS'}
    y=np.array([int(x in ('SZ','AD')) for x in df.diagnosis]);counts=np.bincount(y,minlength=2)
    if min(counts)<5:return {'status':'BLOCKED_TOO_FEW_PER_CLASS','counts':counts.tolist()}
    # Missing participants must be reported; training is exploratory for eligible subset.
    folds=min(int(cfg.get('folds',5)),int(min(counts)))
    repeats=max(1,int(cfg.get('repeats',1)))
    seeds=[int(k) for k in cfg.get('seeds',[2026,2027,2028])]
    jobs=[(repeat,fold,seed) for repeat in range(1,repeats+1) for fold in range(1,folds+1) for seed in seeds]
    selected=[(i,*job) for i,job in enumerate(jobs,1) if i>=job_start and (job_end<=0 or i<=job_end)]
    signature=sha(manifest.read_bytes().hex()+'|'+json.dumps({k:cfg.get(k) for k in ('epochs','batch_size','windows_per_participant','validation_fraction','learning_rate','weight_decay','gamma','clip_z','folds','repeats','seeds')},sort_keys=True))
    if not run_train:
        for i,r,f,s in selected:
            stat=o/'TRAIN'/ds/f'job{i:04d}'/'metrics.json'
            log(o,f'{ds} JOB PLAN {i}/{len(jobs)} repeat={r} fold={f} seed={s} completed={stat.is_file()}')
        return {'status':'DRY_RUN','planned_total':len(jobs),'selected_jobs':len(selected)}
    cls,source=official_model(cfg,o)
    jsonwrite(o/'AUDIT/MODEL_SOURCE_STATUS.json',source)
    if cls is None:return source
    dev='cuda' if torch.cuda.is_available() and cfg.get('device','auto')!='cpu' else 'cpu'
    if cfg.get('device')=='cuda' and not torch.cuda.is_available():log(o,'Requested CUDA unavailable; falling back to CPU')
    log(o,f'{ds} model official verified. TRAIN device={dev} jobs={len(selected)}')
    bags=arrays_from_manifest(df)
    labels=dict(zip(df.participant_id,y.tolist()))
    allids=df.participant_id.to_numpy();n_epochs=int(cfg.get('epochs',30));n_batch=int(cfg.get('batch_size',128));n_draws=int(cfg.get('windows_per_participant',64));clip=float(cfg.get('clip_z',12.))
    for jobno,rep,fold,seed in selected:
        dir=o/'TRAIN'/ds/f'job{jobno:04d}';dir.mkdir(parents=True,exist_ok=True)
        success=dir/'metrics.json';failure=dir/'error.json'
        if success.is_file() and json.loads(success.read_text()).get('status')=='COMPLETE':
            old=json.loads(success.read_text())
            if old.get('experiment_signature')==signature:
                log(o,f'{ds} JOB {jobno} ALREADY COMPLETE; skip');continue
            jsonwrite(failure,{'status':'BLOCKED_CHANGED_EXPERIMENT','reason':'Existing completed job was generated with a different manifest/config. Refuse to overwrite it; use new output_root.'})
            log(o,f'{ds} JOB {jobno} BLOCKED: config or manifest changed since previous training');continue
        try:
            skf=StratifiedKFold(n_splits=folds,shuffle=True,random_state=2026+rep)
            tr_idx,te_idx=list(skf.split(allids,y))[fold-1]
            ids_train=allids[tr_idx];ids_test=allids[te_idx];labels_train=y[tr_idx]
            tr_ids,val_ids=train_test_split(ids_train,test_size=float(cfg.get('validation_fraction',.2)),stratify=labels_train,random_state=seed)
            if (set(tr_ids)&set(val_ids)) or (set(tr_ids)&set(ids_test)) or (set(val_ids)&set(ids_test)):raise RuntimeError('Participant leakage in split')
            pd.DataFrame([{'participant_id':sid,'split':'train' if sid in tr_ids else 'validation' if sid in val_ids else 'test'} for sid in allids]).to_csv(dir/'split.csv',index=False)
            C=bags[allids[0]].shape[1];sumx=np.zeros(C,float);sum2=np.zeros(C,float);cnt=0
            for sid in tr_ids:
                x=bags[sid].astype('float64');idx=np.linspace(0,len(x)-1,min(len(x),n_draws),dtype=int);a=x[idx]
                sumx+=a.sum(axis=(0,2));sum2+=(a*a).sum(axis=(0,2));cnt+=a.shape[0]*a.shape[2]
            mu=(sumx/cnt).astype('float32');std=np.sqrt(np.maximum(sum2/cnt-(sumx/cnt)**2,1e-8)).astype('float32')
            np.savez(dir/'train_only_norm.npz',mean=mu,std=std,channels=df.iloc[0].channels)
            torch.manual_seed(seed);np.random.seed(seed)
            net=model_init(cls,C,dev)
            opt=torch.optim.Adam(net.parameters(),lr=float(cfg.get('learning_rate',.0005)),weight_decay=float(cfg.get('weight_decay',1e-8)))
            sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=float(cfg.get('gamma',.98)))
            ckpt=dir/'best.pt';resume=dir/'resume.pt';history=[];best=-1;start_epoch=1
            if resume.exists():
                data=torch.load(resume,map_location='cpu',weights_only=False)
                if (data.get('jobno'),data.get('dataset'),data.get('experiment_signature'))!=(jobno,ds,signature):raise RuntimeError('Resume metadata/config mismatch; use a separate output directory')
                net.load_state_dict(data['model']);opt.load_state_dict(data['optimizer']);sched.load_state_dict(data['scheduler'])
                if 'torch_rng' in data:torch.set_rng_state(data['torch_rng'])
                if dev=='cuda' and 'cuda_rng' in data:torch.cuda.set_rng_state_all(data['cuda_rng'])
                start_epoch=int(data['epoch'])+1;best=float(data['best']);history=list(data['history'])
                log(o,f'{ds} JOB {jobno} RESUME from epoch {start_epoch}')
            for epoch in range(start_epoch,n_epochs+1):
                net.train();rng=np.random.default_rng(seed+epoch*100003+rep*1009+fold*101)
                sample=[]
                for sid in tr_ids:
                    x=bags[sid];indices=rng.choice(len(x),size=n_draws,replace=len(x)<n_draws)
                    sample.extend((sid,int(k)) for k in indices)
                rng.shuffle(sample)
                losses=[]
                for j in range(0,len(sample),n_batch):
                    part=sample[j:j+n_batch]
                    x=np.stack([bags[sid][k] for sid,k in part]);lab=np.array([labels[sid] for sid,k in part],dtype=np.int64)
                    x=np.clip((x-mu[None,:,None])/std[None,:,None],-clip,clip)
                    x=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)).to(dev);lab=torch.from_numpy(lab).to(dev)
                    opt.zero_grad(set_to_none=True);z=net(x);loss=F.cross_entropy(z,lab);loss.backward();opt.step();losses.append(float(loss.detach().cpu()))
                    if j==0 or (j//n_batch+1)%10==0:
                        log(o,f'{ds} JOB {jobno}/{len(jobs)} epoch {epoch}/{n_epochs} batch {j//n_batch+1}/{math.ceil(len(sample)/n_batch)} loss={losses[-1]:.5f}')
                sched.step()
                val=predict(net,bags,val_ids,labels,mu,std,dev,clip,n_batch)
                bacc=float(balanced_accuracy_score(val.y_true,(val.prob_ad_or_sz>=.5).astype(int)))
                history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_bacc':bacc})
                if bacc>best+1e-10:
                    best=bacc;torch.save({'model':net.state_dict(),'epoch':epoch,'best_val_bacc':bacc,'source':source},ckpt)
                statept={'dataset':ds,'jobno':jobno,'epoch':epoch,'best':best,'model':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'history':history,'experiment_signature':signature,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if dev=='cuda' else []}
                temp=dir/'resume.partial.pt';torch.save(statept,temp);os.replace(temp,resume)
                pd.DataFrame(history).to_csv(dir/'history.csv',index=False)
                log(o,f'{ds} JOB {jobno} epoch {epoch}/{n_epochs} completed; val_bacc={bacc:.4f} best={best:.4f}')
            snap=torch.load(ckpt,map_location='cpu',weights_only=True)
            net.load_state_dict(snap['model'],strict=True)
            test=predict(net,bags,ids_test,labels,mu,std,dev,clip,n_batch)
            test['repeat']=rep;test['fold']=fold;test['seed']=seed;test['dataset']=ds
            test.to_csv(dir/'test_predictions.csv',index=False)
            score=float(balanced_accuracy_score(test.y_true,(test.prob_ad_or_sz>=.5).astype(int)))
            jsonwrite(success,{'status':'COMPLETE','dataset':ds,'job_number':jobno,'repeat':rep,'fold':fold,'seed':seed,
                               'n_train':len(tr_ids),'n_val':len(val_ids),'n_test':len(ids_test),'test_bacc':score,
                               'best_validation_bacc':best,'model_provenance':source,'experiment_signature':signature,
                               'evaluation_type':'WITHIN_COHORT_PARTICIPANT_DISJOINT_CV_NOT_EXTERNAL'})
            resume.unlink(missing_ok=True);failure.unlink(missing_ok=True)
            log(o,f'{ds} JOB {jobno} FINISHED test_bacc={score:.4f}')
        except Exception as e:
            jsonwrite(failure,{'status':'ERROR_JOB','job_number':jobno,'error':str(e),'traceback':traceback.format_exc()})
            log(o,f'{ds} JOB {jobno} ERROR {type(e).__name__}: {e}; see {failure} (other jobs continue)')
            if cfg.get('stop_on_job_error',False):break
    completed=sum((o/'TRAIN'/ds/f'job{i:04d}'/'metrics.json').is_file() for i in range(1,len(jobs)+1))
    result={'status':'FINISHED_ALL_JOBS' if completed==len(jobs) else 'PARTIAL_JOBS','n_expected':len(jobs),'n_completed':completed,
            'results_root':str(o/'TRAIN'/ds)}
    jsonwrite(o/'TRAIN'/ds/'TRAIN_STATUS.json',result)
    return result

def report(cfg,ds):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,f1_score,confusion_matrix
    o=ensure_paths(cfg);d=o/'TRAIN'/ds
    matches=[]
    for path in sorted(d.glob('job*/test_predictions.csv')):
        meta=path.parent/'metrics.json'
        if not meta.is_file():continue
        if json.loads(meta.read_text()).get('status')!='COMPLETE':continue
        matches.append(pd.read_csv(path))
    if not matches:return {'status':'NO_TRAINING_RESULTS'}
    allpred=pd.concat(matches,ignore_index=True)
    resultdir=o/'REPORT'/ds;resultdir.mkdir(parents=True,exist_ok=True)
    allpred.to_csv(resultdir/'ALL_TEST_PREDICTIONS.csv',index=False)
    subj=allpred.groupby(['participant_id','y_true'],as_index=False).agg(p1=('prob_ad_or_sz','mean'),n_models=('prob_ad_or_sz','size'))
    if subj.participant_id.duplicated().any():return {'status':'ERROR_CONFLICTING_PARTICIPANT_LABELS'}
    subj.to_csv(resultdir/'OUT_OF_FOLD_PARTICIPANT_MEANS.csv',index=False)
    true=subj.y_true.to_numpy(int);p1=subj.p1.to_numpy(float);hat=(p1>=.5).astype(int)
    metrics={'accuracy':float(accuracy_score(true,hat)),'balanced_accuracy':float(balanced_accuracy_score(true,hat)),
             'macro_f1':float(f1_score(true,hat,average='macro',zero_division=0)),
             'auroc':float(roc_auc_score(true,p1)) if len(np.unique(true))==2 else None,
             'confusion_matrix':confusion_matrix(true,hat,labels=[0,1]).tolist()}
    expected=int(cfg.get('repeats',1))*int(cfg.get('folds',5))*len(cfg.get('seeds',[2026,2027,2028]))
    answer={'status':'CV_COMPLETE' if len(matches)==expected else 'CV_PARTIAL','n_completed_models':len(matches),'n_expected_models':expected,
            'n_unique_participants':len(subj),'metrics':metrics,'not_external_validation':True,
            'note':'Out-of-fold model predictions pooled by participant; if run set is incomplete the summary is preliminary.'}
    jsonwrite(resultdir/'CV_REPORT.json',answer)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        scores=[metrics[k] for k in ('accuracy','balanced_accuracy','macro_f1','auroc')]
        fig,ax=plt.subplots(figsize=(7,4));ax.bar(['Accuracy','BAcc','F1','AUROC'],scores);ax.set_ylim(0,1);ax.set_title(f'{ds} - participant CV (NOT external validation)')
        fig.tight_layout();fig.savefig(resultdir/'PERFORMANCE.png',dpi=180);fig.savefig(resultdir/'PERFORMANCE.pdf');plt.close(fig)
    except Exception as e:log(o,f'Plot warning for {ds}: {e}')
    return answer

def bundle(cfg):
    import zipfile
    o=ensure_paths(cfg);path=o/'R11_V5_REVIEW_RESULTS.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for fol in ('AUDIT','REPORT','LOGS'):
            if (o/fol).exists():
                for p in (o/fol).rglob('*'):
                    if p.is_file() and p.stat().st_size<10_000_000:z.write(p,p.relative_to(o))
        for p in (o/'TRAIN').rglob('*') if (o/'TRAIN').exists() else []:
            if p.name in ('metrics.json','error.json','history.csv','test_predictions.csv','split.csv','TRAIN_STATUS.json'):
                z.write(p,p.relative_to(o))
    log(o,f'REVIEW ZIP: {path} ({path.stat().st_size/1e6:.2f} MB)');return str(path)

def run(cfg,step,datasets,jstart,jend,dry):
    o=ensure_paths(cfg);statuses={}
    for ds in datasets:
        try:
            if step=='prepare':status=process_one(cfg,ds)
            elif step=='train':status=cv_task(cfg,ds,jstart,jend,not dry)
            elif step=='report':status=report(cfg,ds)
            else:raise ValueError(step)
        except Exception as e:
            status={'status':'ERROR_UNHANDLED','error':str(e),'traceback':traceback.format_exc()}
            jsonwrite(o/'AUDIT'/f'{ds}_{step.upper()}_ERROR.json',status)
        statuses[ds]=status
        log(o,f'*** {ds} {step}: {status.get("status")} ***')
    jsonwrite(o/'RUN_STATUS.json',{'step':step,'datasets':statuses})
    bundle(cfg)
    return statuses

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--step',choices=['prepare','train','report'],required=True)
    p.add_argument('--dataset',choices=['ASZED_153','ADFSU','ALL'],default='ALL')
    p.add_argument('--job-start',type=int,default=1);p.add_argument('--job-end',type=int,default=0)
    p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    try:
        cfg=json.loads(Path(a.config).read_text());datasets=['ASZED_153','ADFSU'] if a.dataset=='ALL' else [a.dataset]
        stat=run(cfg,a.step,datasets,a.job_start,a.job_end,a.dry_run)
        print('STATUS SUMMARY: ',json.dumps({k:v.get('status') for k,v in stat.items()}),flush=True)
    except Exception as e:
        print('CONFIG ERROR:',type(e).__name__,str(e),flush=True)
        traceback.print_exc()
