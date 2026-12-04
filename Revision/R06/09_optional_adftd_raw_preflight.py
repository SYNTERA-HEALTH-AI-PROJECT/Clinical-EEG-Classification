import argparse
from pathlib import Path
from r06_common import *

EXTS={".set",".edf",".bdf",".fif",".vhdr"}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);ap.add_argument("--raw-root",default="");a=ap.parse_args()
    cfg=load_config(a.config);out=Path(cfg["output_root"])/"09_OPTIONAL_ADFTD_RAW";out.mkdir(parents=True,exist_ok=True)
    root=Path(a.raw_root) if a.raw_root else resolve_existing(cfg["adftd_raw_bids_candidates"],"ADFTD raw BIDS root",required=False)
    if root is None or not root.is_dir():
        atomic_json(out/"STATUS.json",{"status":"SKIPPED","reason":"ADFTD raw BIDS root not available"})
        print("SKIPPED: ADFTD raw BIDS root not available");return
    files=[p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS and "derivatives" not in [x.lower() for x in p.parts]]
    if not files:
        atomic_json(out/"STATUS.json",{"status":"SKIPPED","reason":"No non-derivative MNE-readable EEG files found","root":str(root)})
        print("SKIPPED: no non-derivative EEG recordings found");return
    pd.DataFrame({"raw_eeg_file":[str(p) for p in files]}).to_csv(out/"raw_eeg_inventory.csv",index=False)
    atomic_json(out/"STATUS.json",{"status":"RAW_AVAILABLE","root":str(root),"n_raw_eeg_files":len(files),
                                   "action":"Run a raw-ADFTD QC replication before manuscript finalisation; do not treat derivative-only files as raw QC evidence."})
    print(f"RAW ADFTD EEG AVAILABLE: {len(files)} files. Inventory written to {out}")
if __name__=="__main__":main()
