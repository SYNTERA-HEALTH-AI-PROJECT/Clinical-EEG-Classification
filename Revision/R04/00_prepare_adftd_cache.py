import argparse, json, shutil, zipfile, fcntl
from pathlib import Path
import pandas as pd
EXPECTED_BINARY_SUBJECTS=65;EXPECTED_BINARY_WINDOWS=53215;EXPECTED_FTD_SUBJECTS=23;EXPECTED_THREECLASS_SUBJECTS=88;EXPECTED_THREECLASS_WINDOWS=69794

def pidcol(df):
    for c in ["participant_id","subject_id","original_rec"]:
        if c in df.columns:return c
    raise ValueError(df.columns.tolist())
def locate(root,name):
    m=list(root.rglob(name))
    if len(m)!=1:raise RuntimeError(f"Expected one {name}; found {m}")
    return m[0]
def validate(df,data,name):
    need=set(df.crop_file.astype(str));have={p.name for p in data.glob('*.npy')};miss=need-have
    if miss:raise RuntimeError(f"{name}: {len(miss)} missing; first={sorted(miss)[:10]}")
    if len(need)!=len(df):raise RuntimeError(f"{name}: duplicate crop_file rows")
def subjnum(pid):return int(str(pid).split('-')[-1])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--force',action='store_true');a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());ac=cfg['adftd_archives'];bz=Path(ac['binary_zip']);fz=Path(ac['ftd_addon_zip']);cache=Path(ac['cache_root']);cache.mkdir(parents=True,exist_ok=True)
    lockp=cache/'.prepare.lock'
    with lockp.open('w') as lf:
      fcntl.flock(lf,fcntl.LOCK_EX)
      manifest=cache/'R04_ADFTD_PREPARED_MANIFEST.json'
      if manifest.is_file() and not a.force:
        j=json.loads(manifest.read_text());root=Path(j['prepared_root']);b=root/'annot_all_hc-ad.csv';t=root/'annot_all_hc-ftd-ad.csv';data=root/'data'
        if b.is_file() and t.is_file() and data.is_dir():
            bd=pd.read_csv(b);td=pd.read_csv(t);validate(bd,data,'binary');validate(td,data,'threeclass')
            if len(bd)==EXPECTED_BINARY_WINDOWS and bd[pidcol(bd)].nunique()==EXPECTED_BINARY_SUBJECTS and len(td)==EXPECTED_THREECLASS_WINDOWS and td[pidcol(td)].nunique()==EXPECTED_THREECLASS_SUBJECTS:
                print('ADFTD CACHE READY - REUSED');print(manifest);return
      if not bz.is_file():raise FileNotFoundError(bz)
      if not fz.is_file():raise FileNotFoundError(fz)
      work=cache/'work';shutil.rmtree(work,ignore_errors=True);be=work/'binary';fe=work/'ftd';be.mkdir(parents=True);fe.mkdir(parents=True)
      with zipfile.ZipFile(bz) as z:z.extractall(be)
      bann=locate(be,'annot_all_hc-ad.csv');root=bann.parent;data=root/'data';bd=pd.read_csv(bann);bp=pidcol(bd)
      if len(bd)!=EXPECTED_BINARY_WINDOWS or bd[bp].nunique()!=EXPECTED_BINARY_SUBJECTS:raise RuntimeError(f"Unexpected binary payload: rows={len(bd)} subjects={bd[bp].nunique()}")
      validate(bd,data,'binary')
      with zipfile.ZipFile(fz) as z:z.extractall(fe)
      fann=locate(fe,'annot_ftd_only.csv');fd=fann.parent/'data';ftd=pd.read_csv(fann);fp=pidcol(ftd)
      if ftd[fp].nunique()!=EXPECTED_FTD_SUBJECTS:raise RuntimeError(f"Unexpected FTD subjects: {ftd[fp].nunique()}")
      validate(ftd,fd,'ftd')
      for fn in ftd.crop_file.astype(str).unique():
          s=fd/fn;d=data/fn
          if d.exists():raise RuntimeError(f"FTD filename collision: {d}")
          shutil.copy2(s,d)
      b=bd.copy();
      if bp!='original_rec':b=b.rename(columns={bp:'original_rec'})
      b['label']=b.original_rec.map(lambda x:2 if 1<=subjnum(x)<=36 else 0)
      f=ftd.copy();
      if fp!='original_rec':f=f.rename(columns={fp:'original_rec'})
      f['label']=1
      tri=pd.concat([b[['crop_file','label','original_rec']],f[['crop_file','label','original_rec']]],ignore_index=True)
      if len(tri)!=EXPECTED_THREECLASS_WINDOWS or tri.original_rec.nunique()!=EXPECTED_THREECLASS_SUBJECTS:raise RuntimeError(f"Unexpected threeclass: rows={len(tri)} subjects={tri.original_rec.nunique()}")
      tp=root/'annot_all_hc-ftd-ad.csv';tri.to_csv(tp,index=False);validate(tri,data,'threeclass');shutil.rmtree(fe,ignore_errors=True)
      j={'status':'READY','prepared_root':str(root),'data_dir':str(data),'binary_annotation':str(bann),'threeclass_annotation':str(tp),'binary_windows':len(bd),'binary_subjects':int(bd[bp].nunique()),'threeclass_windows':len(tri),'threeclass_subjects':int(tri.original_rec.nunique()),'source_binary_zip':str(bz),'source_ftd_addon_zip':str(fz)}
      manifest.write_text(json.dumps(j,indent=2));print('ADFTD PREP COMPLETE');print(json.dumps(j,indent=2))
if __name__=='__main__':main()
