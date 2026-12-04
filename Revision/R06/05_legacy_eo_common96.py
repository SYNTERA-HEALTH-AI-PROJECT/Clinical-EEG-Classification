import argparse, io, json, zipfile
from pathlib import Path
import pandas as pd
from r06_common import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args()
    cfg=load_config(a.config);out=Path(cfg["output_root"])/"05_LEGACY_EO_COMMON96";out.mkdir(parents=True,exist_ok=True)
    zpath=resolve_existing(condition_cfg(cfg,"ASEEG_EO").get("legacy_result_zip_candidates",[]),
                           "legacy EO V5 result ZIP",required=False)
    if zpath is None:
        atomic_json(out/"STATUS.json",{"status":"SKIPPED","reason":"ASEEG_EO_FULL_RESULTS_V5.zip not found"})
        print("SKIPPED: legacy EO ZIP not found");return

    q=load_qc(cfg,"ASEEG_EO");eligible=set(common_subjects(cfg,"ASEEG_EO",q))
    with zipfile.ZipFile(zpath) as z:
        name="03_mtdnet_all/OOF_subject_predictions.csv"
        if name not in z.namelist():raise FileNotFoundError(name)
        d=pd.read_csv(io.BytesIO(z.read(name)))
    if "label" not in d.columns:d["label"]=d.subject_id.astype(str).str.startswith("sz").astype(int)
    full=binary_metrics(d.label,d.mean_probability)
    c=d[d.subject_id.astype(str).isin(eligible)].copy()
    if len(c)!=96:raise RuntimeError(f"Expected 96 retained EO participants, got {len(c)}")
    common=binary_metrics(c.label,c.mean_probability)
    c.to_csv(out/"EO_all_window_model_common96_predictions.csv",index=False)
    atomic_json(out/"metrics.json",{"source_zip":str(zpath),"all97":full,"common96":common,
                                    "excluded":sorted(set(d.subject_id.astype(str))-eligible)})
    print(json.dumps({"all97":full,"common96":common},indent=2))
if __name__=="__main__":main()
