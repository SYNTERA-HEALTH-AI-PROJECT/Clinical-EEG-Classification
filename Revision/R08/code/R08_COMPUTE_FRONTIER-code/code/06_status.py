import argparse,collections,json
from pathlib import Path
from r08_common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=read_cfg(a.config)
 root=Path(cfg['output_root']);jobs=Path(__file__).resolve().parents[1]/'jobs/R08_PROFILING_ASSIGNMENTS.csv'
 import pandas as pd
 J=pd.read_csv(jobs)
 n_done=0;n_skip=0
 for _,j in J.iterrows():
  p=root/'01_PROFILES'/j.task/'rep_main'/j.device/f'bs{int(j.batch_size):03d}'
  yes=(p/'DONE.json').is_file() and (p/'PROFILE.json').is_file()
  if yes:n_done+=1
  else:
   print(f'PENDING job {j.job_id}: {j.task} {j.device} batch={j.batch_size}')
 print(f'MTDNet completed {n_done}/{len(J)} (CPU 12 required, CUDA optional)')
 for p in [root/'00_PREFLIGHT/PREFLIGHT.json',root/'02_SCORES/STATUS.json',root/'03_FINAL/R08_STATUS.json']:
  print(p,('EXISTS' if p.is_file() else 'MISSING'))
if __name__=='__main__':main()
