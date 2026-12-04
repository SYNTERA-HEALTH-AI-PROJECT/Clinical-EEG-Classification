#!/usr/bin/env python3
"""Safety gate for a FUTURE genuinely untouched external cohort. No training.

Required candidate CSV columns: dataset_id, participant_id, diagnosis,
independence_group, channel_verified, data_path, recording_sfreq.
The code checks independence, label availability, physically present files,
and whether this cohort was already used by P1/P2/P3 in R09.
Only pass new, never-used subjects and a new independence group.
"""
import argparse, pandas as pd, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate-csv',type=Path,required=True)
    p.add_argument('--r09-registry-csv',type=Path,required=True)
    p.add_argument('--r09-manifest-csv',type=Path,required=True)
    p.add_argument('--r09-assignments-csv',type=Path,required=True)
    p.add_argument('--output-json',type=Path,required=True)
    a=p.parse_args()
    cand=pd.read_csv(a.candidate_csv);old=pd.read_csv(a.r09_manifest_csv)
    reg=pd.read_csv(a.r09_registry_csv);jobs=pd.read_csv(a.r09_assignments_csv)
    required={'dataset_id','participant_id','diagnosis','independence_group','channel_verified','data_path','recording_sfreq'}
    missing=sorted(required-set(cand.columns));errors=[]
    if missing:errors.append('candidate missing columns: '+','.join(missing))
    else:
        if cand.empty:errors.append('candidate has zero participants')
        if cand.duplicated(['dataset_id','participant_id']).any():errors.append('duplicate participant identities')
        if cand[['dataset_id','participant_id','independence_group']].isna().any().any():errors.append('missing identities/group')
        known_ids=set(zip(old.dataset_id.astype(str),old.participant_id.astype(str)))
        new_ids=set(zip(cand.dataset_id.astype(str),cand.participant_id.astype(str)))
        if known_ids & new_ids:errors.append('participant identity overlap with previously used R09 cohorts')
        oldgroups=set()
        if 'independence_group' in reg.columns:oldgroups.update(reg.independence_group.dropna().astype(str))
        if 'independence_group' in old.columns:oldgroups.update(old.independence_group.dropna().astype(str))
        if oldgroups & set(cand.independence_group.astype(str)):errors.append('independence group already used by R09')
        jobs_text=jobs.to_csv(index=False)
        if any(ds in jobs_text for ds in cand.dataset_id.astype(str).unique()):errors.append('cohort referenced in previous R09 jobs')
        if not cand.channel_verified.astype(str).str.lower().isin(['true','1','yes']).all():errors.append('unverified channel order/montage')
        if (pd.to_numeric(cand.recording_sfreq,errors='coerce')<=0).any():errors.append('invalid sampling rate')
        if not cand.data_path.map(lambda x:Path(x).is_file() if isinstance(x,str) else False).all():errors.append('one or more source files missing')
        if len(cand.diagnosis.dropna().unique())<2:errors.append('cohort has fewer than two diagnosis groups')
    a.output_json.parent.mkdir(parents=True,exist_ok=True)
    result={'status':'ELIGIBLE_FOR_PROSPECTIVE_PROTOCOL_DESIGN_NOT_VALIDATED' if not errors else 'BLOCKED',
            'errors':errors,'participants':len(cand),'note':'A PASS does NOT establish matching preprocessing, approved license, or an untouched test after public protocol registration. Never use this audit to claim completed external validation.'}
    a.output_json.write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps(result,indent=2))
    if errors:raise SystemExit(2)
if __name__=='__main__':main()
