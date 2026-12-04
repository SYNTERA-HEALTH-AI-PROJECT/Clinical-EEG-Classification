import argparse,json,time
from pathlib import Path

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--run-dir',required=True)
 ap.add_argument('--watch',action='store_true')
 ap.add_argument('--interval',type=int,default=30)
 a=ap.parse_args()
 rd=Path(a.run_dir)
 p=rd/'PROGRESS.json'
 log=rd/'progress.log'

 def show():
  print("="*80)
  print("RUN DIR:",rd)
  if p.is_file():
   try:
    d=json.loads(p.read_text())
    for k in [
      'status','stage','task','repeat','fold','seed','device','batch_size',
      'epoch','epochs','batch','batches','average_train_loss',
      'val_balanced_accuracy','best_val_balanced_accuracy','best_epoch',
      'sampling_participant','sampling_total','predict_participant','predict_total',
      'elapsed_minutes','last_update_utc'
    ]:
     if k in d: print(f"{k}: {d[k]}")
   except Exception as e:
    print("Could not parse PROGRESS.json:",e)
  else:
   print("PROGRESS.json not created yet")

  if log.is_file():
   print("\nLAST LOG LINES:")
   lines=log.read_text(errors='replace').splitlines()
   print("\n".join(lines[-15:]))
  else:
   print("progress.log not created yet")

 if not a.watch:
  show();return

 while True:
  show()
  print(f"\nRefreshing in {a.interval}s... Ctrl+C to stop monitor only.")
  time.sleep(a.interval)

if __name__=='__main__':
 main()
