import argparse,json
from pathlib import Path
import pandas as pd
from r04_common import *
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=load_config(a.config);root=Path(cfg['output_root']);out=root/'ALL_TASKS_FINAL';out.mkdir(parents=True,exist_ok=True);rows=[]
 for task in TASKS:
  p=root/task/'06_FINAL/all_baseline_summary.csv'
  if p.is_file():
   d=pd.read_csv(p);d.insert(0,'task',task);rows.append(d)
 if rows:pd.concat(rows,ignore_index=True).to_csv(out/'R04_all_tasks_baseline_summary.csv',index=False)
 status={t:(root/t/'06_FINAL/STATUS.json').is_file() for t in TASKS};(out/'STATUS.json').write_text(json.dumps(status,indent=2));print(status)
if __name__=='__main__':main()
