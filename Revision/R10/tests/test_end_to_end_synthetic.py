"""End-to-end synthetic test. No real EEG findings/claims."""
import sys, json, tempfile, subprocess, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
CODE=HERE/'code'
sys.path.insert(0,str(CODE))
from r09_reference import assemble
from r09_core import load_repo_model,sha256,group_metrics

def test():
 tmp=Path(tempfile.mkdtemp(prefix='R10_SMOKE_'))
 repo=tmp/'modelrepo';p=repo/'src';p.mkdir(parents=True)
 (p/'model.py').write_text('''import torch
from torch import nn
class RNN_EEG(nn.Module):
 def __init__(self,in_nch,first_layer_ch,lstm_nch,post_lin_weights,out_nch):
  super().__init__();self.fc=nn.Linear(in_nch,out_nch)
 def forward(self,x):return self.fc(x.mean(dim=-1))
''')
 base=tmp/'r09';out=tmp/'r10';ch=['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']
 manifests=[]
 ids=[]
 for diag in ('HC','AD'):
  for i in range(12):
   sid=f'{diag}_{i:03d}';ids.append(sid)
   f=tmp/'raw'/(sid+'.npz');f.parent.mkdir(parents=True,exist_ok=True)
   rng=np.random.default_rng(71+i+(100 if diag=='AD' else 0))
   X=(rng.standard_normal((5,19,128))*0.3+(0.12 if diag=='AD' else -0.12)).astype(np.float32)
   np.savez(f,X=X)
   manifests.append({'dataset_id':'ADFTD_BINARY','participant_id':sid,'diagnosis':diag,'sex':'F' if i%2==0 else 'M','site':'synthetic','filepath':str(f),'sfreq':'128','channels':','.join(ch),'unit':'uV','input_layout':'window_bank_NCT','source_identifier':'synthetic'})
   cid='C19_'+hashlib.sha256(','.join(ch).encode()).hexdigest()[:10]
   dest=base/'00_HARMONIZED'/'ADFTD_BINARY'/cid/'subjects'/(sid+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
   np.savez(dest,X=X,channels=np.array(ch))
   dest.with_suffix('.done.json').write_text('{}')
 pd.DataFrame(manifests).to_csv(tmp/'participants_manifest.csv',index=False)
 pd.DataFrame([{'dataset_id':'ADFTD_BINARY','disease_family':'AD','independence_group':'ad','active':True,'channel_verified':True,'recording_state':'unknown','expected_channels':19,'notes':'synthetic'}]).to_csv(tmp/'datasets_registry.csv',index=False)
 training={'epochs':2,'batch_size':64,'windows_per_participant_per_epoch':3,'validation_windows_per_participant':5,'learning_rate':0.001,'weight_decay':0.0,'scheduler_gamma':0.98,'seeds':[2026],'repeats':1,'outer_folds':5,'validation_fraction':.2,'log_every_batches':1,'first_layer_ch':64,'lstm_nch':16,'post_lin_weights':[16]}
 reg={'output_root':str(base),'official_repo':str(repo),'official_repo_url':'NO_NETWORK_IN_TEST','official_commit':'dummy','registry_csv':str(tmp/'datasets_registry.csv'),'raw_manifest_csv':str(tmp/'participants_manifest.csv'),'r02_splits_root':str(tmp/'r02'),'harmonize':{'clip_z':12},'training':training}
 regp=tmp/'r09.json';regp.write_text(json.dumps(reg))
 job={'job_id':1,'stage':'P1_WITHIN','family':'AD','sources':'ADFTD_BINARY','target':'ADFTD_BINARY','channels':','.join(ch),'seed':2026,'repeat':1,'fold':1}
 jobdir=base/'01_JOBS';jobdir.mkdir(parents=True);pd.DataFrame([job]).to_csv(jobdir/'R09_ASSIGNMENTS.csv',index=False)
 channels,tr,va,te,meta,prov=assemble(reg,job)
 from torch import save
 model=load_repo_model(reg,19,2,'cpu');refdir=base/'02_RUNS'/'P1_WITHIN'/'job00001';refdir.mkdir(parents=True)
 save({'model':model.state_dict(),'epoch':2,'validation_bacc':0.5,'model_sha256':sha256(p/'model.py')},refdir/'best_val.pt')
 np.savez(refdir/'train_only_norm.npz',mean=np.zeros(19,np.float32),std=np.ones(19,np.float32))
 preds=pd.DataFrame([{'dataset_id':ds,'participant_id':sid,'y_true':int(str(meta.loc[(ds,sid),'diagnosis'])=='AD'),'p1':.6 if str(meta.loc[(ds,sid),'diagnosis'])=='AD' else .4,'n_windows':5} for ds,sid in te]);preds.to_csv(refdir/'test_predictions.csv',index=False)
 (refdir/'run_metrics.json').write_text(json.dumps({'status':'COMPLETE','target':'ADFTD_BINARY','repeat':1,'fold':1,'seed':2026,'n_train':len(tr),'n_val':len(va),'n_test':len(te),'official_source_sha256':sha256(p/'model.py'),'evaluation':group_metrics(preds)}))
 r10cfg=json.loads((HERE/'R10_CONFIG.json').read_text())
 r10cfg.update({'source_root':str(tmp),'r09_output_root':str(base),'r09_config':str(regp),'output_root':str(out),'targets':['ADFTD_BINARY'],'repeats':[1],'augmentations':['time_reverse','temporal_mask','electrode_shuffle','all_three']})
 r10cfg['statistics']['bootstrap_repeats']=50
 config=tmp/'r10cfg.json';config.write_text(json.dumps(r10cfg))
 def run(script,*args):
  cmd=[sys.executable,'-u',str(CODE/script),'--config',str(config),*map(str,args)];print('RUN:',cmd,flush=True)
  subprocess.run(cmd,check=True)
 run('00_preflight_build.py')
 jobrows=pd.read_csv(out/'01_JOBS'/'R10_ASSIGNMENTS.csv');assert len(jobrows)==4
 run('05_run_selected.py','--stage','train','--device','cpu')
 run('05_run_selected.py','--stage','train','--device','cpu')
 run('03_status.py')
 shap_job=int(jobrows.loc[jobrows.arm.eq('electrode_shuffle'),'r10_id'].iloc[0])
 run('02_shap_pair_job.py','--job-id',shap_job,'--device','cpu')
 run('02_shap_pair_job.py','--job-id',shap_job,'--device','cpu')
 run('04_finalize.py')
 assert (out/'04_FINAL'/'R10_paired_bootstrap_permutation_Holm.csv').is_file()
 assert (out/'04_FINAL'/'R10_ADFTD_BINARY_paired_BAcc.pdf').is_file()
 assert json.loads((out/'04_FINAL'/'R10_FINAL_STATUS.json').read_text())['status']=='COMPLETE'
 print('R10 END-TO-END SYNTHETIC TEST PASS:',tmp)
if __name__=='__main__':test()
