"""Pack only the 65 AD/HC subjects into one transport ZIP; preserve local full 88-person data."""
import argparse,json,zipfile
from pathlib import Path
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(a.prepared).resolve();out=Path(a.out).resolve()
 ann=pd.read_csv(root/'annot_all_hc-ad.csv')
 if set(ann.columns)!=set(['crop_file','label','original_rec']) or ann.original_rec.nunique()!=65:raise ValueError('binary annotations incomplete')
 out.parent.mkdir(parents=True,exist_ok=True)
 files=['annot_all_hc-ad.csv','phase15_author_binary_subject_split.csv','phase15_provenance.json','phase15_integrity.json']
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
  for f in files:
   pp=root/f
   if not pp.is_file():raise FileNotFoundError(pp)
   z.write(pp,arcname=f'{root.name}/{f}')
  for j,n in enumerate(ann.crop_file):
   pp=root/'data'/n
   if not pp.is_file():raise FileNotFoundError(pp)
   z.write(pp,arcname=f'{root.name}/data/{n}')
   if (j+1)%5000==0:print('Packed',j+1,'of',len(ann),flush=True)
 with zipfile.ZipFile(out) as z:
  assert z.testzip() is None
  assert len(z.namelist())==len(ann)+len(files)
 print('Ready-to-transfer ZIP:',out,'GB:',round(out.stat().st_size/1e9,2))
if __name__=='__main__':main()
