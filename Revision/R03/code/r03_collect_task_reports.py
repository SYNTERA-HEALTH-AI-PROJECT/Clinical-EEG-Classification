"""
Lightweight collector for the four task report folders.

This script only collects/copies outputs and writes a manifest.
It intentionally does NOT recalculate Holm-adjusted p-values because the exact
multiplicity family should be applied after inspecting the task-level raw
statistics.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

TASKS = ["ASEEG_EC","ASEEG_EO","ADFTD_BINARY","ADFTD_THREECLASS"]

def sha256(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--parts",required=True)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()

    parts=Path(a.parts).expanduser().resolve()
    out=Path(a.out).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)

    manifest=[]
    for task in TASKS:
        src=parts/task
        if not src.is_dir():
            raise FileNotFoundError(src)
        dst=out/"parts"/task
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src,dst)

        for p in dst.rglob("*"):
            if p.is_file():
                manifest.append({
                    "task":task,
                    "relative_path":str(p.relative_to(out)),
                    "bytes":p.stat().st_size,
                    "sha256":sha256(p),
                })

    (out/"COLLECTION_MANIFEST.json").write_text(
        json.dumps(manifest,indent=2),encoding="utf-8"
    )

    print("COLLECTED:",out)
    print("FILES:",len(manifest))
    print("Next step: validate raw statistics, then apply final global Holm correction.")

if __name__=="__main__":
    main()
