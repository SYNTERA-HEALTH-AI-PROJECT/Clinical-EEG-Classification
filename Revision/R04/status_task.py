import argparse,json
from pathlib import Path
from r04_common import *
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--task',required=True,choices=TASKS);a=ap.parse_args();cfg=load_config(a.config);task=a.task;base=Path(cfg['output_root'])/task
 print('TASK',task)
 for i,name in [('01','01_TRIVIAL_METADATA'),('02','02_SIGNAL_FEATURES'),('03','03_CLASSICAL'),('04','04_CONFOUND'),('05','05_EEGNET'),('06','06_FINAL')]:
  p=base/name;done=(p/'DONE.json') if i!='06' else (p/'STATUS.json');print(i,name,'DONE' if done.is_file() else ('PARTIAL' if p.exists() else 'NOT STARTED'))
 ck=base/'02_SIGNAL_FEATURES/checkpoints';
 if ck.is_dir():print('  feature participants saved:',len(list(ck.glob('*.csv'))))
 ck=base/'03_CLASSICAL/checkpoints';
 if ck.is_dir():print('  classical jobs saved:',len(list(ck.glob('*_metrics.json'))),'/150')
 ck=base/'05_EEGNET/runs';
 if ck.is_dir():print('  EEGNet models saved:',len(list(ck.glob('*/metrics.json'))),'/150')
if __name__=='__main__':main()
