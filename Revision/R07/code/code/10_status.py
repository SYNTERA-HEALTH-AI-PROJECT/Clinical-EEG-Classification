import argparse,json,time
from pathlib import Path
import pandas as pd
from r07_common import load_cfg

def count(root,rel):return len(list((root/rel).glob('**/DONE.json')))
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=int,default=60);a=p.parse_args()
    cfg=load_cfg(a.config);root=Path(cfg['out_root']);pkg=Path(__file__).resolve().parents[1]
    stages=[('Main XAI','main','01_MAIN'),('SHAP','shap','02_SHAP'),('Validation rankings','validation_ranking','03_VALIDATION_RANK'),('Retraining','retraining','04_RETRAIN'),('Label randomization','label_random','05_SANITY_LABEL'),('Parameter randomization','parameter_randomization','06_SANITY_PARAMS')]
    def show():
        print('\nR07 progress at',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
        for label,name,folder in stages:
            expected=len(pd.read_csv(pkg/'jobs'/f'R07_{name}_ASSIGNMENTS.csv'))
            print(f'{label:<25} {count(root,folder):>4}/{expected:<4}',flush=True)
        print('Synthetic:',count(root,'07_SYNTHETIC'),'/ seeds chosen',flush=True)
    if not a.watch:show();return
    try:
        while True:show();time.sleep(a.interval)
    except KeyboardInterrupt:print('Monitor stopped')
if __name__=='__main__':main()
