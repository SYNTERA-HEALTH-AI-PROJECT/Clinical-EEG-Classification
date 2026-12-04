"""Integration test of R09 preflight, cache, assignments, training and partial finalisation.
Uses synthetic signals only; does not establish clinical validity.
"""
import sys, subprocess, tempfile, json
from pathlib import Path
import numpy as np
import pandas as pd

PKG=Path(__file__).resolve().parents[1];CODE=PKG/'code'
def run(*args):
 cmd=[sys.executable,'-u',str(CODE/args[0]),*map(str,args[1:])]
 print('RUN',cmd,flush=True);subprocess.run(cmd,check=True)

def smoke():
 tmp=Path(tempfile.mkdtemp(prefix='R09_SMOKE_'))
 repo=tmp/'repo';src=repo/'src';src.mkdir(parents=True)
 (src/'model.py').write_text('''import torch\nfrom torch import nn\nclass RNN_EEG(nn.Module):\n def __init__(self,in_nch,first_layer_ch,lstm_nch,post_lin_weights,out_nch):\n  super().__init__();self.fc=nn.Linear(in_nch,out_nch)\n def forward(self,x):return self.fc(x.mean(dim=-1))\n''')
 chans=['F7','F3','F4','F8','T3','C3','Cz','C4','T4','T5','P3','Pz','P4','T6','O1','O2']
 rows=[]
 for ds in ['WARSAW_SZ','MOSCOW_SZ']:
  for lab in ['HC','SZ']:
   for i in range(10):
    sid=f'{ds}_{lab}_{i}';f=tmp/'raw'/ds/(sid+'.npz');f.parent.mkdir(parents=True,exist_ok=True)
    r=np.random.default_rng(123+i+(0 if lab=='HC' else 600)+(0 if ds=='WARSAW_SZ' else 1000))
    X=(r.normal(0,1,(9,16,128))+(0 if lab=='HC' else .07)).astype(np.float32)
    np.savez_compressed(f,X=X)
    rows.append({'dataset_id':ds,'participant_id':sid,'diagnosis':lab,'sex':'','site':ds,'filepath':str(f),'sfreq':'128','channels':','.join(chans),'unit':'uV','input_layout':'window_bank_NCT','source_identifier':'SYNTHETIC TEST ONLY'})
 pd.DataFrame(rows).to_csv(tmp/'manifest.csv',index=False)
 reg=pd.DataFrame([
  {'dataset_id':ds,'disease_family':'SZ','independence_group':ds,'active':True,'channel_verified':True,'recording_state':'EC','expected_channels':16,'notes':'SYNTHETIC TEST'} for ds in ['WARSAW_SZ','MOSCOW_SZ']
 ]);reg.to_csv(tmp/'registry.csv',index=False)
 cfg=json.loads((PKG/'R09_CONFIG.json').read_text());cfg.update({'official_repo':str(repo),'registry_csv':str(tmp/'registry.csv'),'raw_manifest_csv':str(tmp/'manifest.csv'),'output_root':str(tmp/'result'),'r02_splits_root':str(tmp/'r02')})
 cfg['harmonize'].update({'max_windows_per_participant':9,'min_windows_per_participant':4})
 cfg['training'].update({'epochs':1,'windows_per_participant_per_epoch':4,'validation_windows_per_participant':8,'batch_size':64,'seeds':[2026],'repeats':1,'log_every_batches':1})
 cfg['statistics']['bootstrap_participants']=30
 conf=tmp/'config.json';conf.write_text(json.dumps(cfg,indent=2))
 run('01_preflight.py','--config',conf)
 run('02_build_jobs.py','--config',conf,'--p1-repeats','1')
 run('00_prepare_all.py','--config',conf)
 jobs=pd.read_csv(tmp/'result'/'01_JOBS'/'R09_ASSIGNMENTS.csv')
 assert {'P1_WITHIN','P2_PAIRWISE','P3_SITE_PROBE'}.issubset(set(jobs.stage)),jobs.stage.unique()
 run('03_run_job.py','--config',conf,'--job-id',jobs[jobs.stage.eq('P1_WITHIN')].job_id.iloc[0],'--device','cpu')
 run('03_run_job.py','--config',conf,'--job-id',jobs[jobs.stage.eq('P2_PAIRWISE')].job_id.iloc[0],'--device','cpu')
 run('03_run_job.py','--config',conf,'--job-id',jobs[jobs.stage.eq('P3_SITE_PROBE')].job_id.iloc[0],'--device','cpu')
 run('05_finalize.py','--config',conf,'--allow-partial')
 out=tmp/'result'/'03_FINAL';assert (out/'P4_transfer_gaps.csv').is_file()
 print('SMOKE PASS; fixtures are synthetic; temporary output:',tmp)
if __name__=='__main__':smoke()
