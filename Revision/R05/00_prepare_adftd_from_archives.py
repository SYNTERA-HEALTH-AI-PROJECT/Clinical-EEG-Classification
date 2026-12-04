import argparse,json,shutil,zipfile
from pathlib import Path
import pandas as pd

def find1(root,name):
    m=list(root.rglob(name))
    if len(m)!=1: raise RuntimeError(f"Expected one {name}, found {m}")
    return m[0]

def validate(df,data_dir,name,expected_subjects,expected_rows):
    if df.original_rec.nunique()!=expected_subjects: raise RuntimeError(f"{name}: subjects={df.original_rec.nunique()}")
    if len(df)!=expected_rows: raise RuntimeError(f"{name}: rows={len(df)}")
    missing=[x for x in df.crop_file.astype(str).unique() if not (data_dir/x).is_file()]
    if missing: raise RuntimeError(f"{name}: missing {len(missing)}, first={missing[:10]}")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);ap.add_argument("--force",action="store_true");a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());ac=cfg["adftd_archives"];cache=Path(ac["cache_root"]);manifest=cache/"R05_ADFTD_PREPARED_MANIFEST.json"
    if manifest.is_file() and not a.force:
        j=json.loads(manifest.read_text());root=Path(j["prepared_root"]);data=root/"data"
        b=pd.read_csv(root/"annot_all_hc-ad.csv");t=pd.read_csv(root/"annot_all_hc-ftd-ad.csv")
        validate(b,data,"binary",65,53215);validate(t,data,"threeclass",88,69794)
        print("VALIDATED CACHE EXISTS",root);return

    if cache.exists(): shutil.rmtree(cache)
    btmp=cache/"binary";ftmp=cache/"ftd";btmp.mkdir(parents=True);ftmp.mkdir(parents=True)
    bz=Path(ac["binary_zip"]);fz=Path(ac["ftd_addon_zip"])
    if not bz.is_file() or not fz.is_file(): raise FileNotFoundError((bz,fz))
    with zipfile.ZipFile(bz) as z:z.extractall(btmp)
    bann=find1(btmp,"annot_all_hc-ad.csv");root=bann.parent;data=root/"data"
    b=pd.read_csv(bann);validate(b,data,"binary",65,53215)

    with zipfile.ZipFile(fz) as z:z.extractall(ftmp)
    fann=find1(ftmp,"annot_ftd_only.csv");froot=fann.parent;fdata=froot/"data";f=pd.read_csv(fann)
    if f.original_rec.nunique()!=23: raise RuntimeError(f"FTD subjects={f.original_rec.nunique()}")
    for fn in f.crop_file.astype(str).unique():
        src=fdata/fn;dst=data/fn
        if not src.is_file():raise FileNotFoundError(src)
        if not dst.exists():shutil.copy2(src,dst)

    bb=b.copy()
    bb["label"]=bb.original_rec.map(lambda s:2 if 1<=int(str(s).split("-")[-1])<=36 else 0)
    ff=f.copy();ff["label"]=1
    tri=pd.concat([bb[["crop_file","label","original_rec"]],ff[["crop_file","label","original_rec"]]],ignore_index=True)
    tri.to_csv(root/"annot_all_hc-ftd-ad.csv",index=False)
    validate(tri,data,"threeclass",88,69794)
    shutil.rmtree(ftmp,ignore_errors=True)
    manifest.write_text(json.dumps({"status":"READY","prepared_root":str(root),"data_dir":str(data),
      "binary_subjects":65,"binary_windows":53215,"threeclass_subjects":88,"threeclass_windows":69794},indent=2))
    print("R05 ADFTD PREPARATION COMPLETE",root)
if __name__=="__main__":main()
