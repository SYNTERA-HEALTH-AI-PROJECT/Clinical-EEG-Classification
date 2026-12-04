import argparse, subprocess, json
from pathlib import Path
from r06_common import load_config

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args()
    cfg=load_config(a.config);repo=Path(cfg["official_repo"])
    if not (repo/"src"/"model.py").is_file():
        repo.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","clone",cfg["official_repo_url"],str(repo)],check=True)
    subprocess.run(["git","-C",str(repo),"fetch","--all"],check=True)
    subprocess.run(["git","-C",str(repo),"checkout",cfg["official_commit"]],check=True)
    head=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if head!=cfg["official_commit"]:raise RuntimeError((head,cfg["official_commit"]))
    print("MTDNet pinned commit:",head)
if __name__=="__main__":main()
