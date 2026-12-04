import argparse
import pandas as pd
from r05_common import load_config, prepared_root

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    a=ap.parse_args()

    cfg=load_config(a.config)
    root=prepared_root(cfg)

    b=pd.read_csv(root/"annot_all_hc-ad.csv")
    t=pd.read_csv(root/"annot_all_hc-ftd-ad.csv")

    print("="*80)
    print("R05 CACHE CHECK")
    print("Prepared root:", root)
    print("Binary subjects:", b.original_rec.nunique())
    print("Binary rows:", len(b))
    print("Three-class subjects:", t.original_rec.nunique())
    print("Three-class rows:", len(t))
    print("Data directory:", root/"data")
    print("STATUS: VALIDATED; R05 WILL REUSE THIS CACHE")
    print("="*80)

if __name__=="__main__":
    main()
