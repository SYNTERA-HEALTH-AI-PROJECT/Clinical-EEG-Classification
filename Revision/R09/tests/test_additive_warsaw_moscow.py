"""Synthetic regression tests for append-only assignments and Moscow .eea.
No real EEG results are generated. No calls to Google Drive.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1];C=P/'code';sys.path.insert(0,str(C))
from r09_core import load_signal

def call(script,*arguments):
    cmd=[sys.executable,'-u',str(C/script),*map(str,arguments)]
    z=subprocess.run(cmd,text=True,capture_output=True)
    if z.returncode:raise RuntimeError(f'FAILED {cmd}:\n{z.stdout}\n{z.stderr}')
    return z.stdout

def test_append():
    with tempfile.TemporaryDirectory(prefix='r09_append_') as d:
        root=Path(d);src=root/'input';src.mkdir()
        chans=['F7','F3','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']
        rows=[]
        for ds in ['WARSAW_SZ','MOSCOW_SZ']:
            for diag in ['HC','SZ']:
                for i in range(8):
                    f=src/f'{ds}_{diag}_{i}.npz'
                    np.savez_compressed(f,X=np.ones((9,16,128),np.float32))
                    rows.append({'dataset_id':ds,'participant_id':f.stem,'diagnosis':diag,'sex':'','site':ds,'filepath':str(f),'sfreq':128,'channels':','.join(chans),'unit':'uV','input_layout':'window_bank_NCT','source_identifier':'TEST ONLY'})
        man=root/'manifest.csv';pd.DataFrame(rows).to_csv(man,index=False)
        reg=root/'registry.csv'
        regdf=pd.DataFrame([{'dataset_id':ds,'disease_family':'SZ','independence_group':ds,'active':ds=='WARSAW_SZ','channel_verified':False,'recording_state':'EC','expected_channels':16,'notes':'SYNTHETIC'} for ds in ['WARSAW_SZ','MOSCOW_SZ']]);regdf.to_csv(reg,index=False)
        cfg=json.loads((P/'R09_CONFIG.json').read_text());cfg.update({'registry_csv':str(reg),'raw_manifest_csv':str(man),'output_root':str(root/'result')});cfg['training'].update({'repeats':1,'outer_folds':5,'seeds':[2026]})
        conf=root/'cfg.json';conf.write_text(json.dumps(cfg))
        call('02_build_jobs.py','--config',conf)
        p=root/'result/01_JOBS/R09_ASSIGNMENTS.csv';original=pd.read_csv(p);assert len(original)==5
        # Existing completed run would remain at job00001 after adding Moscow.
        a=root/'result/02_RUNS/P1_WITHIN/job00001';a.mkdir(parents=True)
        (a/'run_metrics.json').write_text(json.dumps({'status':'COMPLETE','stage':'P1_WITHIN','sources':'WARSAW_SZ','target':'WARSAW_SZ','family':'SZ','job_id':1}))
        regdf['active']=True;regdf.to_csv(reg,index=False)
        text=call('02_build_jobs.py','--config',conf)
        updated=pd.read_csv(p)
        assert len(updated)==10,(len(updated),text)
        assert updated.head(5).to_csv(index=False)==original.to_csv(index=False)
        assert (updated.iloc[5:].target=='MOSCOW_SZ').all()
        assert (a/'run_metrics.json').exists()
        info=call('06_run_selected.py','--config',conf,'--datasets','ALL','--dry-run')
        assert 'already COMPLETE 1' in info and 'pending 9' in info,info
        call('02_build_jobs.py','--config',conf)
        assert len(pd.read_csv(p))==10, 'Second build appended duplicates'
        assert list((root/'result/01_JOBS/history').glob('*.csv'))
        print('APPEND TEST PASS: prior 5 job identities and COMPLETE run preserved; Moscow +5 appended.')

def test_eea():
    with tempfile.TemporaryDirectory(prefix='r09_eea_') as d:
        root=Path(d);hc=root/'ASEEG/EXTERNAL_R09_INPUTS/MOSCOW_HC';sz=root/'ASEEG/EXTERNAL_R09_INPUTS/MOSCOW_SZ';hc.mkdir(parents=True);sz.mkdir(parents=True)
        for folder in [hc,sz]:
            for n in range(5):
                arr=np.arange(16*7680,dtype=np.float32) * .00001
                np.savetxt(folder/f'sample{n:02d}.eea',arr,fmt='%.5f')
        cfg=json.loads((P/'R09_CONFIG.json').read_text());cfg.update({'registry_csv':str(root/'reg.csv'),'raw_manifest_csv':str(root/'manifest.csv')})
        conf=root/'cfg.json';conf.write_text(json.dumps(cfg))
        call('00_import_existing.py','--config',conf,'--moscow-hc-dir',hc,'--moscow-sz-dir',sz)
        m=pd.read_csv(root/'manifest.csv')
        assert len(m)==10 and set(m.diagnosis)=={'HC','SZ'}
        row=m.iloc[0];x,fs,kind,names=load_signal(row)
        assert x.shape==(16,7680) and fs==128 and kind=='continuous' and len(names)==16
        reg=pd.read_csv(root/'reg.csv');assert str(reg.loc[reg.dataset_id=='MOSCOW_SZ','channel_verified'].iloc[0]).lower()=='false'
        print('MOSCOW TEST PASS: .eea ASCII import, labels, shape and UNVERIFIED montage.')

if __name__=='__main__':test_append();test_eea();print('ALL ADDITIVE TESTS PASS')
