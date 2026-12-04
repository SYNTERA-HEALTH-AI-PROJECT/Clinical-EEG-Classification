"""One-entry R11 runner. 0 setup, 1 baselines, 2 confounds, 3 calibration, 4 raw if available, 5 external readiness, 6 P3 readiness, 7 provenance, 8 export.
 No dishonest completion of missing-data dependencies. Resume is per job.
"""
from __future__ import annotations
import argparse,subprocess,sys,traceback
from pathlib import Path
from common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--device',default='auto');ap.add_argument('--max-baseline-jobs',type=int,default=0);ap.add_argument('--start',type=int,default=1);ap.add_argument('--end',type=int,default=100000);ap.add_argument('--skip-baselines',action='store_true');ap.add_argument('--include-ablations',action='store_true');ap.add_argument('--ablation-repeats',type=int,default=1);ap.add_argument('--ablation-datasets',default='ASEEG_EC,ASEEG_EO,ADFTD_BINARY');ap.add_argument('--stage',choices=['all','preflight','baselines','ablations','reports','export'],default='all');a=ap.parse_args()
 cfg=jload(a.config);p=Path(__file__).parent;steps=[]
 if a.stage in ('all','preflight'):steps.append(('00_setup.py',[]))
 if a.stage in ('all','baselines') and not a.skip_baselines:
  opts=['--start',str(a.start),'--end',str(a.end)]
  if a.max_baseline_jobs>0:opts+=['--max-jobs',str(a.max_baseline_jobs)]
  steps.append(('01_extended_baselines.py',opts))
 if a.stage=='ablations' or (a.stage=='all' and a.include_ablations):
  steps.append(('08_model_montage_ablations.py',['--repeats',str(a.ablation_repeats),'--datasets',a.ablation_datasets,'--start',str(a.start),'--end',str(a.end),'--device',a.device]))
 if a.stage in ('all','reports'):
  steps += [('02_confound_audit.py',[]),('02b_covariate_baselines.py',['--start',str(a.start),'--end',str(a.end)]),('03_calibration_and_fusion.py',[]),('04_raw_adftd_qc.py',[]),('05_external_holdout.py',['--action','readiness']),('06_pooled_lodo.py',['--action','readiness']),('10_aggregate_new_results.py',[]),('11_reviewer_checklist.py',[]),('07_provenance_export.py',[])]
 if a.stage in ('all','export'):
  steps.append(('07_provenance_export.py',['--archive']));steps.append(('08_status.py',[]))
 failures=[]
 for file,extra in steps:
  cmd=[sys.executable,'-u',str(p/file),'--config',str(a.config),*extra]
  print('\n'+'='*70+'\nR11 RUN',file,' '.join(extra)+'\n'+'='*70,flush=True)
  r=subprocess.run(cmd,check=False)
  if r.returncode:
   failures.append({'step':file,'returncode':r.returncode})
   print('FAILED:',file,'exit',r.returncode,flush=True)
   if file=='00_setup.py':break
 write(outdir(cfg)/'00_AUDIT/ORCHESTRATOR_RESULT.json',{'status':'COMPLETE_WITH_BLOCKERS' if not failures else 'PARTIAL_WITH_ERRORS','failed_steps':failures,'steps_attempted':len(steps),'note':'BLOCKED_NEW_COHORT_REQUIRED is an honest data blocker, not a program error'})
 if failures:raise SystemExit('R11 finished with program failures in: '+repr(failures))

if __name__=='__main__':main()
