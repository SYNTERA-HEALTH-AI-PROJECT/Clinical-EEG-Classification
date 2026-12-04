#!/usr/bin/env python3
"""R11 experiments: baselines, clinical covariates, ablations, calibration, reports.
Reads R09 only; all R11 outputs are generated in a separate FRESH directory.
"""
from __future__ import annotations
import argparse,datetime,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DEFAULT_SOURCE=Path('/content/drive/MyDrive/ASEEG')
DEFAULT_BASE=Path('/content/drive/.shortcut-targets-by-id/1KxPf76AequWGEd2x_j1_C228irT5QNwR/ASEEG2/Revision/CLINICAL_EEG_REVISION_RESULTS')

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def store(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def command(cfg,script,*args):
 cmd=[sys.executable,'-u',str(ROOT/'code'/script),'--config',str(cfg),*map(str,args)]
 logdir=Path(read(cfg)['r11_output_root'])/'00_RUN_LOGS';logdir.mkdir(parents=True,exist_ok=True)
 logfile=logdir/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+script.replace('.py','')+'.log')
 print('\nRUN:',' '.join(cmd),'\nLOG:',logfile,flush=True)
 with logfile.open('w') as f:
  f.write('COMMAND: '+' '.join(cmd)+'\n');f.flush()
  proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in proc.stdout:print(line,end='',flush=True);f.write(line)
  status=proc.wait()
 if status:raise RuntimeError(f'R11: {script} returned {status}; see log for traceback: {logfile}')
 return logfile

def main():
 a=argparse.ArgumentParser(description='R11 complete experimental code from fresh output directory')
 a.add_argument('--phase',choices=['setup','baselines','covariates','ablations','reports','export','status','repair-moscow','all'],default='status')
 a.add_argument('--source-root',type=Path,default=DEFAULT_SOURCE)
 a.add_argument('--results-root',type=Path,default=DEFAULT_BASE)
 a.add_argument('--start',type=int,default=1);a.add_argument('--end',type=int,default=907)
 a.add_argument('--ablations-repeats',type=int,default=1);a.add_argument('--ablation-datasets',default='ASEEG_EC,ASEEG_EO,ADFTD_BINARY')
 a.add_argument('--with-ablations',action='store_true')
 a.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
 a.add_argument('--r09-config-override',type=Path,default=None)
 a.add_argument('--moscow-source-root',type=Path,default=None,help='Optional Drive folder with HC/ and SZ/ source recordings, used read-only for provenance repair')
 a.add_argument('--dry-run',action='store_true')
 args=a.parse_args()
 out=args.results_root/'R11_REVIEW_CLOSURE_FRESH';cfgpath=out/'00_CONFIG/R11_CONFIG_RUNTIME.json';out.mkdir(parents=True,exist_ok=True)
 if cfgpath.is_file():
  cfg=read(cfgpath)
  if Path(cfg['r11_output_root']).resolve()!=out.resolve():raise RuntimeError('Existing R11 runtime config targets a different output root; refusing to mix experiments')
  if Path(cfg['r09_output_root']).resolve()!=(args.results_root/'R09_CROSS_COHORT').resolve():raise RuntimeError('Existing R11 runtime config refers to a different R09 source')
 else:
  cfg=read(ROOT/'R11_CONFIG.json')
  cfg.update(source_root=str(args.source_root),r09_output_root=str(args.results_root/'R09_CROSS_COHORT'),r11_output_root=str(out),package_root=str(ROOT))
  if args.r09_config_override:cfg['r09_config_override']=str(args.r09_config_override)
  if args.moscow_source_root:cfg['moscow_source_root']=str(args.moscow_source_root)
  store(cfgpath,cfg)
 if args.moscow_source_root and cfg.get('moscow_source_root')!=str(args.moscow_source_root):
  cfg['moscow_source_root']=str(args.moscow_source_root);store(cfgpath,cfg)
 if Path(cfg.get('package_root',str(ROOT))).resolve()!=ROOT.resolve():
  cfg['package_root']=str(ROOT);store(cfgpath,cfg)  # only the code location changes, never the science recipe.
 print('R11 runtime config:',cfgpath,'\nR09 READ ONLY:',cfg['r09_output_root'],'\nR11 output:',cfg['r11_output_root'])
 if args.dry_run:
  print('DRY RUN: no scripts executed; requested',args.phase,'job window',args.start,'..',args.end,'ablation repeats',args.ablations_repeats)
  print('R11 does not include unverified ADFSU labels, a new independent holdout, or new pooled cohorts.')
  return
 phase=args.phase
 if phase in ('setup','all'):command(cfgpath,'00_setup.py')
 if phase=='repair-moscow':command(cfgpath,'00_repair_moscow_metadata.py')
 if phase in ('baselines','all'):
  command(cfgpath,'01_extended_baselines.py','--start',args.start,'--end',args.end)
 if phase in ('covariates','all'):
  command(cfgpath,'02b_covariate_baselines.py','--start',args.start,'--end',args.end)
 if phase=='ablations' or (phase=='all' and args.with_ablations):
  command(cfgpath,'08_model_montage_ablations.py','--repeats',args.ablations_repeats,'--datasets',args.ablation_datasets,'--start',args.start,'--end',args.end,'--device',args.device)
 if phase in ('reports','all'):
  # Original final reporting also records scientific blockers; a failure remains visible in logs.
  command(cfgpath,'09_run_all.py','--stage','reports','--skip-baselines')
 if phase in ('export','all'):
  command(cfgpath,'09_run_all.py','--stage','export','--skip-baselines')
 if phase in ('status','all'):
  command(cfgpath,'08_status.py')
 print('\nR11 requested operation completed. No new external-scoring claim is made.',flush=True)
if __name__=='__main__':main()
