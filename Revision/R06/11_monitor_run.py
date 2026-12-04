import argparse,json,time
from pathlib import Path
def show(rd):
    rd=Path(rd);p=rd/"PROGRESS.json";log=rd/"progress.log"
    print("="*80)
    print("RUN:",rd)
    if p.is_file():
        try:print(json.dumps(json.loads(p.read_text()),indent=2))
        except Exception as e:print("Cannot parse PROGRESS.json:",e)
    else:print("PROGRESS.json not created yet.")
    if log.is_file():
        lines=log.read_text(errors="replace").splitlines()
        print("\nLAST 25 LOG LINES:")
        print("\n".join(lines[-25:]))
    else:print("progress.log not created yet.")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-dir",required=True);ap.add_argument("--watch",action="store_true");ap.add_argument("--interval",type=int,default=30);a=ap.parse_args()
    if not a.watch:show(a.run_dir);return
    while True:
        show(a.run_dir);time.sleep(a.interval)
if __name__=="__main__":main()
