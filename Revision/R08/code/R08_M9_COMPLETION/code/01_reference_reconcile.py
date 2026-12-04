#!/usr/bin/env python3
"""Reproduce the official *released* MTDNet ADFTD configuration, not an inferred paper config."""
import argparse,json,subprocess,sys,re,hashlib
from pathlib import Path
from r08_common import analytic_macs

def atomic_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));tmp.replace(p)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--repo',default='/content/MTDNet')
 ap.add_argument('--output-root',required=True)
 ap.add_argument('--setup-repo',action='store_true',help='Clone/check out published official commit if absent; requires Internet')
 ap.add_argument('--official-commit',default='d545846321331d74684a3f86e20d9e0a7bb4b20d')
 a=ap.parse_args();repo=Path(a.repo)
 if a.setup_repo:
  if not (repo/'.git').exists():subprocess.run(['git','clone','https://github.com/unimib-islab/MTDNet.git',str(repo)],check=True)
  subprocess.run(['git','-C',str(repo),'fetch','origin',a.official_commit],check=True)
  subprocess.run(['git','-C',str(repo),'checkout','--detach',a.official_commit],check=True)
 if not (repo/'src/model.py').is_file() or not (repo/'src/single_fold.py').is_file():raise FileNotFoundError('Missing official src/model.py or src/single_fold.py. Supply --repo or --setup-repo.')
 if (repo/'.git').is_dir():
  current=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
  if current!=a.official_commit:raise RuntimeError(f'Official commit mismatch: {current}; expected {a.official_commit}')
 else:raise RuntimeError('Reference repo has no .git: cannot verify official commit. Use --setup-repo.')
 src=(repo/'src/single_fold.py').read_text(encoding='utf8')
 patterns={'first_layer_ch':'first_layer_ch\\s*=\\s*32\\s*\\*\\s*2','lstm_nch':'lstm_nch\\s*=\\s*16','post_lin_weights':'post_lin_weights\\s*=\\s*\\[\\s*16\\s*\\]'}
 checked={k:bool(re.search(v,src)) for k,v in patterns.items()}
 if not all(checked.values()):raise RuntimeError(f'Expected official ADFTD constructor evidence absent: {checked}. Inspect official script; do not force identification.')
 import torch
 sys.path.insert(0,str(repo/'src'))
 from model import RNN_EEG
 reports=[]
 for t,n in [('ADFTD_BINARY',500),('ASEEG_EC_INPUT_LENGTH_CONTROL',128)]:
  model=RNN_EEG(in_nch=19,first_layer_ch=64,lstm_nch=16,post_lin_weights=[16],out_nch=2).cpu().eval()
  x=torch.zeros(1,19,n)
  ops=analytic_macs(model,x)
  row={'task':t,'input_channels':19,'input_samples':n,'out_classes':2,'first_layer_ch':64,'lstm_nch':16,'post_lin_weights':[16], 'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'MACs_matmul':ops['estimated_macs'],'FLOPs_2x_MAC':ops['estimated_flops_2x']}
  reports.append(row);print('OFFICIAL SOURCE:',row,flush=True)
 out=Path(a.output_root)/'04_M9_CLOSEOUT';out.mkdir(parents=True,exist_ok=True)
 import pandas as pd
 pd.DataFrame(reports).to_csv(out/'OFFICIAL_REFERENCE_REPRODUCED.csv',index=False)
 report={'status':'OFFICIAL_CODE_CONFIG_VERIFIED_PUBLISHED_DISCREPANCY_UNRESOLVED','repo_commit':a.official_commit,
  'single_fold_sha256':hashlib.sha256((repo/'src/single_fold.py').read_bytes()).hexdigest(),
  'model_py_sha256':hashlib.sha256((repo/'src/model.py').read_bytes()).hexdigest(),
  'source_evidence':checked,'architecture':{'first_layer_ch':64,'lstm_nch':16,'post_lin_weights':[16],'in_nch':19,'out_nch':2},
  'published_paper_claim':{'approx_params':20500,'approx_FLOPs':1800000,'source':'Zini et al., Biomedical Signal Processing and Control (2026), DOI 10.1016/j.bspc.2025.109321'},
  'reproduced':reports,'note':'Original paper reports 20.5K/1.8M; official training script at pinned commit instantiates 64/16/[16]. Candidate 32/16 approximates reported parameter count but is not verified as the original model. Reasons for published discrepancy unresolved. Counted MACs exclude non-matrix ops and I/O.'}
 atomic_json(out/'REFERENCE_RECONCILIATION.json',report)
 (out/'REFERENCE_MANUSCRIPT_NOTE.txt').write_text('The released official ADFTD training script (commit '+a.official_commit+') instantiates RNN_EEG with first_layer_ch=64, lstm_nch=16 and post_lin_weights=[16]. For a 19-channel, 500-sample binary input, this configuration contains '+str(reports[0]['trainable_parameters'])+' trainable parameters and requires an estimated '+str(reports[0]['MACs_matmul'])+' multiply-accumulate operations per window, or '+str(reports[0]['FLOPs_2x_MAC'])+' FLOPs using 2 FLOPs per MAC. These figures differ from the approximately 20.5K parameters and 1.8M FLOPs quoted in the published paper. Because the exact configuration and counting convention underlying the published figures could not be confirmed, the values are reported separately rather than treated as equivalent.\n',encoding='utf8')
 print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
