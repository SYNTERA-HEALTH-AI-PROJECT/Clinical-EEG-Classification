#!/usr/bin/env python3
"""R10 augmentation experiments: fresh training, paired attribution, statistics, and export.
The verified R09 baseline data and splits are read-only inputs.
"""
from __future__ import annotations
import argparse, datetime, json, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DEFAULT_ASEEG=Path('/content/drive/MyDrive/ASEEG')
DEFAULT_ASEEG2=Path('/content/drive/.shortcut-targets-by-id/1KxPf76AequWGEd2x_j1_C228irT5QNwR/ASEEG2')
R09_SUBPATH='Revision/CLINICAL_EEG_REVISION_RESULTS'

def read(p):return json.loads(Path(p).read_text())
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def run(script,cfg,arguments=()):
 cmd=[sys.executable,'-u',str(ROOT/'code'/script),'--config',str(cfg),*map(str,arguments)]
 logroot=Path(read(cfg)['output_root'])/'00_RUN_LOGS';logroot.mkdir(parents=True,exist_ok=True)
 log=logroot/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+script.replace('.py','')+'.log')
 print('COMMAND:', ' '.join(cmd),'\nLOG:',log,flush=True)
 with log.open('w') as fp:
  fp.write('COMMAND: '+' '.join(cmd)+'\n');fp.flush()
  proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in proc.stdout:
   print(line,end='',flush=True);fp.write(line)
  ret=proc.wait()
 if ret:raise RuntimeError(f'R10 script failed: {script} (exit={ret}); exact traceback/log: {log}')
 return log

def folders(args):
 base=Path(args.aseeg2_root)/R09_SUBPATH
 return base/'R10_RECIPE_AUGMENTATION_FRESH',base/'R10_RECIPE_AUGMENTATION_ASEEG_EC_EO_FRESH'

def setup(args):
 if not (ROOT/'reference/R09_ASSIGNMENTS_VERIFIED_907.csv').is_file():raise FileNotFoundError('Verified R09 assignment snapshot missing from release')
 binary,states=folders(args)
 config_repair=ROOT/'code/00_config_repair.py'
 cmd=[sys.executable,'-u',str(config_repair),'--source-root',str(args.source_root),'--aseeg2-root',str(args.aseeg2_root),'--package-root',str(ROOT),'--r10-name','R10_RECIPE_AUGMENTATION_FRESH']
 if args.r09_config:cmd+=['--r09-config',str(args.r09_config)]
 print('R10 CONFIG RECONCILIATION:', ' '.join(cmd),flush=True)
 subprocess.run(cmd,check=True)
 cfg=binary/'00_CONFIG/R10_CONFIG_RUNTIME.json'
 if not cfg.is_file():raise FileNotFoundError(cfg)
 original=read(cfg)
 if original.get('targets')!=['ADFTD_BINARY']:raise RuntimeError('Existing R10 binary config has unexpected targets; must not overwrite!')
 statecfg=states/'00_CONFIG/R10_CONFIG_RUNTIME.json';new=dict(original,targets=['ASEEG_EC','ASEEG_EO'],output_root=str(states))
 if statecfg.is_file() and read(statecfg)!=new:raise RuntimeError(f'Existing EC/EO config differs from proposed R10 recipe; manual review required: {statecfg}')
 if not statecfg.is_file():save(statecfg,new)
 # Previously observed R09 EO job 268 may lack train-only normalization.
 # Recover only into R10, after testing two existing R09 control normalizers.
 # If the controls do not match R09, stop rather than introducing a guessed normalizer.
 source_norm=binary.parent/'R09_CROSS_COHORT/02_RUNS/P1_WITHIN/job00268/train_only_norm.npz'
 if not source_norm.is_file():
  recovered=states/'00_RECOVERED_R09_NORMALIZERS/job00268/train_only_norm.npz'
  if not recovered.is_file():
   print('R09 job 268 normalizer missing; attempting source-verified R10-local recovery (NO R09 EDIT)',flush=True)
   run('00_recover_r09_normalization.py',statecfg,['--job-id','268','--controls','267','269'])
 for label,p in [('ADFTD_BINARY',cfg),('ASEEG_EC_EO',statecfg)]:
  print('PREFLIGHT',label,flush=True)
  run('00_preflight_build.py',p,['--setup-repo'])
  import pandas as pd
  j=pd.read_csv(Path(read(p)['output_root'])/'01_JOBS/R10_ASSIGNMENTS.csv')
  expected=600 if label=='ADFTD_BINARY' else 1200
  if len(j)!=expected:raise RuntimeError(f'{label}: expected {expected} R10 training jobs, found {len(j)}')
  print('OK',label,len(j),'job assignments by augmentation:\n',j.groupby(['target','arm']).size().to_string())
 return cfg,statecfg

def existing(args):
 b,s=folders(args)
 paths=[b/'00_CONFIG/R10_CONFIG_RUNTIME.json',s/'00_CONFIG/R10_CONFIG_RUNTIME.json']
 for f in paths:
  if not f.is_file():raise RuntimeError('Missing runtime config. Run --phase setup first: '+str(f))
 return paths

def one(args,cfg,phase):
 if phase in ('train','shap'):
  cmd=['--stage',phase,'--device',args.device]
  if args.start is not None:cmd+=['--start',str(args.start)]
  if args.end is not None:cmd+=['--end',str(args.end)]
  if args.dry_run:cmd+=['--dry-run']
  run('05_run_selected.py',cfg,cmd)
 elif phase=='status':run('03_status.py',cfg)
 elif phase=='report':run('04_finalize.py',cfg,(['--allow-partial'] if args.allow_partial else []))
 elif phase=='export':run('06_export_results.py',cfg)
 else:raise ValueError(phase)

def main():
 ap=argparse.ArgumentParser(description='R10 binary AD and ASEEG EC/EO: one unified, resume-safe source release.')
 ap.add_argument('--phase',choices=['setup','status','train','shap','report','export','all'],default='status')
 ap.add_argument('--which',choices=['all','adftd','aseeg'],default='all')
 ap.add_argument('--start',type=int,default=None);ap.add_argument('--end',type=int,default=None)
 ap.add_argument('--dry-run',action='store_true');ap.add_argument('--allow-partial',action='store_true')
 ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
 ap.add_argument('--source-root',type=Path,default=DEFAULT_ASEEG)
 ap.add_argument('--aseeg2-root',type=Path,default=DEFAULT_ASEEG2)
 ap.add_argument('--r09-config',type=Path,default=None)
 args=ap.parse_args()
 if args.phase in ('setup','all'):cfgs=setup(args)
 else:cfgs=existing(args)
 if args.phase=='setup':return
 chosen=cfgs if args.which=='all' else [cfgs[0] if args.which=='adftd' else cfgs[1]]
 phases=['train','shap','report','export','status'] if args.phase=='all' else [args.phase]
 for phase in phases:
  for cfg in chosen:
   print('\n=== R10',phase,'TARGETS',read(cfg)['targets'],'===',flush=True)
   one(args,cfg,phase)
 print('R10 requested operation finished. Re-read per-target status; no raw data or R09 results have been copied or overwritten.')
if __name__=='__main__':main()
