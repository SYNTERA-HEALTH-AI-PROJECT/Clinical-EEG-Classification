#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd


def locate_one(candidates, label):
    existing = [Path(p) for p in candidates if Path(p).exists()]
    if not existing:
        raise FileNotFoundError(
            f"{label} not found. Checked:\n" + "\n".join(map(str, candidates))
        )
    return existing[0]


def find_prepared_root(extract_dir: Path, annotation_name: str) -> Path:
    hits = list(extract_dir.rglob(annotation_name))
    if len(hits) != 1:
        raise RuntimeError(
            f"Expected exactly one {annotation_name} under {extract_dir}; got {hits}"
        )
    return hits[0].parent


def verify_aseeg_root(root: Path, dataset: str, expected_subjects: int):
    subject_manifest = root / "subject_manifest.csv"
    segment_manifest = root / "segment_manifest.csv"
    subjects_dir = root / "subjects"

    for p in [subject_manifest, segment_manifest, subjects_dir]:
        if not p.exists():
            raise FileNotFoundError(p)

    sm = pd.read_csv(subject_manifest)
    sg = pd.read_csv(segment_manifest)

    id_col = "subject_id"
    if id_col not in sm.columns:
        raise RuntimeError(f"{subject_manifest}: subject_id missing")

    if sm[id_col].nunique() != expected_subjects:
        raise RuntimeError(
            f"{dataset}: expected {expected_subjects} participants, "
            f"got {sm[id_col].nunique()}"
        )

    if len(list(subjects_dir.glob("*.npz"))) != expected_subjects:
        raise RuntimeError(
            f"{dataset}: NPZ count does not match expected participant count."
        )

    shape_rows = []
    for sid in sm[id_col].astype(str):
        p = subjects_dir / f"{sid}.npz"
        if not p.is_file():
            raise FileNotFoundError(p)

        with np.load(p, allow_pickle=False) as z:
            if "X" not in z or "starts" not in z:
                raise RuntimeError(f"{p}: X/starts missing")

            X = z["X"]
            starts = z["starts"]

            if X.ndim != 3 or tuple(X.shape[1:]) != (19, 128):
                raise RuntimeError(f"{p}: unexpected X shape {X.shape}")

            if len(X) != len(starts):
                raise RuntimeError(f"{p}: X/starts length mismatch")

            shape_rows.append(
                {
                    "dataset": dataset,
                    "participant_id": sid,
                    "n_windows": len(X),
                    "shape": str(tuple(X.shape)),
                }
            )

    return sm, sg, pd.DataFrame(shape_rows)


def maybe_build_ftd_addon(preferred_zip: Path, raw_ds004504: Path, pipeline_root: Path):
    if preferred_zip.is_file():
        return preferred_zip

    script_candidates = [
        pipeline_root / "code" / "phase13" / "prepare_ftd_addon.py",
        pipeline_root / "code" / "phase15" / "prepare_ftd_addon.py",
    ]
    script = next((p for p in script_candidates if p.is_file()), None)

    if script is None:
        raise FileNotFoundError(
            f"FTD addon ZIP is missing: {preferred_zip}\n"
            "and prepare_ftd_addon.py could not be found in ASEEG_FULL_PIPELINE."
        )

    if not (raw_ds004504 / "participants.tsv").is_file():
        raise FileNotFoundError(
            f"FTD addon ZIP is missing and raw ds004504 is unavailable: {raw_ds004504}"
        )

    out_dir = preferred_zip.parent / "Phase15_ADFTD_FTD_ADDON"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "-q",
            "install",
            "mne",
            "pandas",
            "numpy",
        ],
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            "-u",
            str(script),
            "--root",
            str(raw_ds004504),
            "--out",
            str(out_dir),
            "--zip-out",
            str(preferred_zip),
        ],
        check=True,
    )

    if not preferred_zip.is_file():
        raise RuntimeError("FTD addon generation did not create the expected ZIP.")

    return preferred_zip


def build_adftd_index(binary_root: Path, ftd_root: Path, participants_tsv: Path, out: Path):
    bin_ann = pd.read_csv(binary_root / "annot_all_hc-ad.csv")
    ftd_ann = pd.read_csv(ftd_root / "annot_ftd_only.csv")
    participants = pd.read_csv(participants_tsv, sep="\t")

    if not {"participant_id", "Group"}.issubset(participants.columns):
        raise RuntimeError("participants.tsv missing participant_id/Group")

    group_map = dict(
        zip(
            participants["participant_id"].astype(str),
            participants["Group"].astype(str).str.strip().str.upper(),
        )
    )

    rows = []

    for source, ann, data_root in [
        ("binary_zip", bin_ann, binary_root / "data"),
        ("ftd_addon_zip", ftd_ann, ftd_root / "data"),
    ]:
        for r in ann.itertuples(index=False):
            sid = str(r.original_rec)
            group = group_map.get(sid)

            if group not in {"A", "C", "F"}:
                raise RuntimeError(f"{sid}: invalid/missing Group={group}")

            diagnosis = {"A": "AD", "C": "HC", "F": "FTD"}[group]
            three_label = {"C": 0, "F": 1, "A": 2}[group]
            binary_label = {"C": 0, "A": 1}.get(group, np.nan)

            crop = str(r.crop_file)
            path = data_root / crop

            if not path.is_file():
                raise FileNotFoundError(path)

            m = re.search(r"_seg(\d+)\.npy$", crop)
            if not m:
                raise RuntimeError(f"Cannot parse temporal segment index from {crop}")

            rows.append(
                {
                    "participant_id": sid,
                    "Group": group,
                    "diagnosis": diagnosis,
                    "binary_label": binary_label,
                    "threeclass_label": three_label,
                    "segment_index": int(m.group(1)),
                    "crop_file": crop,
                    "crop_path": str(path),
                    "source": source,
                }
            )

    idx = pd.DataFrame(rows)

    if idx[idx["diagnosis"].isin(["HC", "AD"])]["participant_id"].nunique() != 65:
        raise RuntimeError("ADFTD binary index does not contain 65 participants.")

    if idx["participant_id"].nunique() != 88:
        raise RuntimeError("ADFTD three-class index does not contain 88 participants.")

    if idx.groupby("participant_id")["diagnosis"].nunique().max() != 1:
        raise RuntimeError("ADFTD participant diagnosis inconsistency.")

    idx = idx.sort_values(["participant_id", "segment_index"]).reset_index(drop=True)
    idx.to_csv(out / "R03_ADFTD_CROP_INDEX.csv", index=False)

    counts = (
        idx.groupby(["diagnosis"])
        .agg(
            participants=("participant_id", "nunique"),
            windows=("crop_file", "size"),
        )
        .reset_index()
    )
    counts.to_csv(out / "R03_ADFTD_CROP_COUNTS.csv", index=False)

    return idx, counts


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out",
        default="/content/drive/MyDrive/ASEEG/Revision/CLINICAL_EEG_REVISION_RESULTS/R03_INPUT_AUDIT",
    )
    ap.add_argument(
        "--local-work",
        default="/content/R03_EXISTING_INPUTS",
    )
    ap.add_argument(
        "--pipeline-root",
        default="/content/drive/MyDrive/ASEEG_FULL_PIPELINE",
    )
    args = ap.parse_args()

    out = Path(args.out)
    work = Path(args.local_work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # ASEEG: use PRE-REVIEW prepared payloads directly.
    # ------------------------------------------------------------
    ec_root = locate_one(
        [
            "/content/drive/MyDrive/ASEEG_MTDNET_PHASE2/all_windows",
        ],
        "ASEEG EC all_windows root",
    )

    eo_root = locate_one(
        [
            "/content/drive/MyDrive/ASEEG_EO_FULL_V5/WORK/01_all_windows",
        ],
        "ASEEG EO all_windows root",
    )

    ec_sm, ec_sg, ec_shapes = verify_aseeg_root(ec_root, "ASEEG_EC", 101)
    eo_sm, eo_sg, eo_shapes = verify_aseeg_root(eo_root, "ASEEG_EO", 97)

    pd.concat([ec_shapes, eo_shapes], ignore_index=True).to_csv(
        out / "R03_ASEEG_PREPARED_INPUT_AUDIT.csv",
        index=False,
    )

    # ------------------------------------------------------------
    # ADFTD: use PRE-REVIEW transport ZIPs directly.
    # ------------------------------------------------------------
    binary_zip = locate_one(
        [
            "/content/drive/MyDrive/MTDNET_DATASETS/Phase13_AD_binary_ready.zip",
            "/content/drive/MyDrive/MTDNET_DATASETS/Phase15_AD_binary_ready.zip",
        ],
        "ADFTD binary prepared ZIP",
    )

    raw_ds004504 = Path("/content/drive/MyDrive/MTDNET_DATASETS/ds004504")

    pipeline_candidates = [
        Path(args.pipeline_root),
        Path("/content/ASEEG_FULL_PIPELINE"),
    ]
    pipeline_root = next((p for p in pipeline_candidates if p.is_dir()), pipeline_candidates[0])

    preferred_ftd = Path(
        "/content/drive/MyDrive/MTDNET_DATASETS/Phase15_ADFTD_FTD_addon.zip"
    )
    ftd_zip = maybe_build_ftd_addon(
        preferred_ftd,
        raw_ds004504,
        pipeline_root,
    )

    binary_extract = work / "binary"
    ftd_extract = work / "ftd"

    if not binary_extract.exists():
        binary_extract.mkdir(parents=True)
    if not ftd_extract.exists():
        ftd_extract.mkdir(parents=True)

    # Always verify transport ZIP integrity before reuse.
    with zipfile.ZipFile(binary_zip) as z:
        if z.testzip() is not None:
            raise RuntimeError("Binary prepared ZIP is damaged.")
        if not list(binary_extract.rglob("annot_all_hc-ad.csv")):
            z.extractall(binary_extract)

    with zipfile.ZipFile(ftd_zip) as z:
        if z.testzip() is not None:
            raise RuntimeError("FTD addon ZIP is damaged.")
        if not list(ftd_extract.rglob("annot_ftd_only.csv")):
            z.extractall(ftd_extract)

    binary_root = find_prepared_root(binary_extract, "annot_all_hc-ad.csv")
    ftd_root = find_prepared_root(ftd_extract, "annot_ftd_only.csv")

    participants_tsv = raw_ds004504 / "participants.tsv"
    if not participants_tsv.is_file():
        raise FileNotFoundError(participants_tsv)

    idx, counts = build_adftd_index(
        binary_root,
        ftd_root,
        participants_tsv,
        out,
    )

    provenance = {
        "status": "COMPLETE",
        "ASEEG_EC_root": str(ec_root),
        "ASEEG_EO_root": str(eo_root),
        "ADFTD_binary_zip": str(binary_zip),
        "ADFTD_binary_prepared_root": str(binary_root),
        "ADFTD_ftd_zip": str(ftd_zip),
        "ADFTD_ftd_prepared_root": str(ftd_root),
        "ADFTD_participants_tsv": str(participants_tsv),
        "policy": (
            "R03 reuses the exact pre-review prepared payloads whenever available. "
            "No new ASEEG segmentation and no new ADFTD binary crop generation are performed."
        ),
    }

    (out / "R03_INPUT_PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(provenance, indent=2))
    print()
    print("ADFTD crop counts:")
    print(counts.to_string(index=False))
    print()
    print("R03 existing-input preflight COMPLETE.")


if __name__ == "__main__":
    main()
