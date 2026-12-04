import argparse,json,time
from pathlib import Path

def show(run_dir):
    rd=Path(run_dir);p=rd/'PROGRESS.json';log=rd/'progress.log'
    print('='*90)
    print('RUN:',rd)
    if p.is_file():
        try:
            d=json.loads(p.read_text())
            keys=['status','stage','task','seed','device','epoch','epochs','batch','batches','average_train_loss','val_macro_f1','val_balanced_accuracy','best_val_macro_f1','best_val_balanced_accuracy','best_epoch','epoch_minutes','stage_minutes','elapsed_minutes','last_update_utc']
            for k in keys:
                if k in d:print(f'{k}: {d[k]}')
        except Exception as e:print('PROGRESS.json parse error:',e)
    else:print('PROGRESS.json not created yet')
    if log.is_file():
        print('\nLAST 25 LOG LINES:')
        print('\n'.join(log.read_text(errors='replace').splitlines()[-25:]))
    else:print('progress.log not created yet')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',required=True);ap.add_argument('--watch',action='store_true');ap.add_argument('--interval',type=int,default=30);a=ap.parse_args()
    if not a.watch:show(a.run_dir);return
    try:
        while True:
            show(a.run_dir);print(f'\nrefresh in {a.interval}s ... Ctrl+C stops monitor only');time.sleep(a.interval)
    except KeyboardInterrupt:print('\nmonitor stopped')
if __name__=='__main__':main()
