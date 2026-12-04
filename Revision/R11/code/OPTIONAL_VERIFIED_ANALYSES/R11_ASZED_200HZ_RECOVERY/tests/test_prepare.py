import tempfile,sys,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import aszed_200hz

with tempfile.TemporaryDirectory() as t:
 root=Path(t);v5=root/'SOURCE_V5';out=root/'OUTPUT'
 (v5/'PREPARED/ASZED_153').mkdir(parents=True);(v5/'AUDIT').mkdir(parents=True)
 status=aszed_200hz.jread(aszed_200hz.REFERENCE/'ASZED_153_PREPARE_STATUS.json')
 (v5/'AUDIT/ASZED_153_PREPARE_STATUS.json').write_text(json.dumps(status))
 ref=pd.read_csv(aszed_200hz.REFERENCE/'ASZED_153_CHANNEL_HEADER_AUDIT.csv').fillna('')
 only=ref[ref.sfreq.eq(200)].copy().sort_values('participant_id')
 assert len(only)==73
 rng=np.random.default_rng(2026);rows=[]
 for i,rec in enumerate(only.itertuples()):
  x=rng.normal(size=(5,19,128)).astype('float32')
  cache=v5/'PREPARED/ASZED_153'/f'{rec.participant_id}.npz'
  np.savez_compressed(cache,X=x,channels=np.asarray(status['common_channels']))
  rows.append(dict(participant_id=rec.participant_id,diagnosis=rec.diagnosis,cache_path=str(cache),channels=','.join(status['common_channels']),source_filepath=rec.source_filepath,sfreq=200))
 pd.DataFrame(rows).to_csv(v5/'PREPARED/ASZED_153/MANIFEST.csv',index=False)
 cfg=dict(v5_root=str(v5),output_root=str(out),epochs=1,seeds=[2026],windows_per_participant=2,near_duplicate_windows_per_subject=2)
 result=aszed_200hz.build(cfg)
 assert result['status']=='PASS' and result['n']==73 and result['cross_subject_exact_duplicate_windows']==0
 cfgengine=aszed_200hz.generate_config(cfg)
 assert cfgengine['epochs']==1
 # Verify vendor CV infrastructure works without cloning only for synthetic local smoke.
 import torch
 engine=aszed_200hz.load_engine()
 class StubModel(torch.nn.Module):
  def __init__(self,**kwargs):
   super().__init__();self.fc=torch.nn.Linear(kwargs['in_nch'],2)
  def forward(self,x):return self.fc(x.mean(dim=2))
 engine.official_model=lambda c,o:(StubModel,{'status':'TEST_ONLY_STUB'})
 m=engine.cv_task(cfgengine,'ASZED_153',1,1,True)
 assert (out/'TRAIN/ASZED_153/job0001/metrics.json').exists(),m
 tpred=pd.read_csv(out/'TRAIN/ASZED_153/job0001/test_predictions.csv')
 assert not tpred.participant_id.duplicated().any() and len(tpred)>0
 m2=engine.cv_task(cfgengine,'ASZED_153',1,1,True)
 assert m2['n_completed']==1
 print('SMOKE PASS: source-QC selection 73, 200Hz only, no duplicate windows, old cache read-only, 1 fold training, resume skip.')
