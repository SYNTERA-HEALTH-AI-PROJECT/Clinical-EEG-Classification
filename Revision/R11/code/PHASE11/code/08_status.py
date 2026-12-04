from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=jload(a.config);root=outdir(cfg)
 print('\n=== R11 CLOSURE — ACTUAL STATUS ===')
 for file in sorted((root/'00_AUDIT').glob('*.json')):
  try:
   d=jload(file)
   print(file.stem,':',d.get('status','n/a'),d.get('detail','')[:160])
  except Exception:pass
 jobs=list((root/'02_BASELINES').glob('job*/DONE.json')) if (root/'02_BASELINES').is_dir() else []
 print('M3 matched covariate-only jobs complete:',sum(jload(f).get('status')=='COMPLETE' for f in (root/'03_CONFOUNDERS/MODEL_BASELINES').glob('job*/DONE.json')) if (root/'03_CONFOUNDERS/MODEL_BASELINES').is_dir() else 0)
 print('Montage/width ablation run_metrics complete:',len(list((root/'08_ABLATIONS/02_RUNS').glob('*/*/run_metrics.json'))) if (root/'08_ABLATIONS/02_RUNS').is_dir() else 0)
 print('Matched baseline P1 jobs complete:',sum(jload(f).get('status')=='COMPLETE' for f in jobs),'of expected 900')
 print('External files scored:',len(list((root/'06_EXTERNAL_HOLDOUT').glob('*/ONE_SHOT_EVALUATION.json'))) if (root/'06_EXTERNAL_HOLDOUT').is_dir() else 0)
 print('NOTE: M4/M6 cannot be marked closed without a truly independent external cohort and strict protocol; M12 deferred as requested.')

if __name__=='__main__':main()
