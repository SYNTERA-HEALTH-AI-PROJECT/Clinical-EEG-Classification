#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
R01 — ASEEG public provenance audit (v2: variable-duration safe)
----------------------------------------------------------------

Uses the exact ASEEG archives already stored on Google Drive:

    /content/drive/MyDrive/ASEEG/EC.rar
    /content/drive/MyDrive/ASEEG/EO.rar
    /content/drive/MyDrive/ASEEG/participants info.xlsx

IMPORTANT DATA-RELEASE FINDING
==============================
The Scientific Data article states that each public file contains a
19 × 38,400 matrix (300 s at 128 Hz). However, the official Zenodo
archives (verified here by the published MD5 checksums) contain a
small number of shorter recordings.

Therefore this script:
- REQUIRES exactly 19 channels for every recording.
- DOES NOT require every recording to have exactly 38,400 samples.
- Derives the actual duration from n_samples / 128.
- Flags all recordings that differ from the nominal 300 s.
- Treats those cases as a public-release/article discrepancy, not as
  corrupted user files, provided the official archive MD5 passes.

Default inputs:
    /content/drive/MyDrive/ASEEG/

Default outputs:
    /content/drive/MyDrive/CLINICAL_EEG_REVISION_RESULTS/
        R01_ASEEG_PROVENANCE/
"""

from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import subprocess

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat


# =====================================================================
# Official public-release checksums from Zenodo record 18029536
# =====================================================================
EXPECTED_MD5 = {
    "EC.rar": "327f855a27593985f35e8a4a1643a2fc",
    "EO.rar": "019f81936e8272c339285540239a5f12",
    "participants info.xlsx": "cc6191896fd6713e23657e06a0e060ae",
}

SUPPLEMENT_URL = (
    "https://media.springernature.com/original/"
    "springer-static/esm/art%3A10.1038%2Fs41597-026-07968-9/"
    "MediaObjects/41597_2026_7968_MOESM1_ESM.rar"
)

EXPECTED_PUBLIC_COUNTS = {
    ("EC", "HC"): 50,
    ("EC", "SZ"): 51,
    ("EO", "HC"): 50,
    ("EO", "SZ"): 47,
}

EXPECTED_CHANNELS = 19
PUBLIC_FS = 128.0
NOMINAL_DURATION_SEC = 300.0
NOMINAL_SAMPLES = int(PUBLIC_FS * NOMINAL_DURATION_SEC)  # 38,400


# =====================================================================
# Utilities
# =====================================================================
def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def ensure_unar() -> None:
    if shutil.which("unar") is None:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "unar"],
            check=True,
        )


def extract_rar(src: Path, dest: Path) -> None:
    ensure_unar()
    dest.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "unar",
            "-quiet",
            "-force-overwrite",
            "-output-directory",
            str(dest),
            str(src),
        ],
        check=True,
    )


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)

    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()

        total = int(r.headers.get("content-length", 0))
        done = 0

        with dest.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if not chunk:
                    continue

                f.write(chunk)
                done += len(chunk)

                if total:
                    print(
                        f"{dest.name}: "
                        f"{100.0 * done / total:.1f}%",
                        flush=True,
                    )

    return dest


def canonical_subject_id(path: Path) -> str:
    return path.stem.replace(" ", "").lower()


def infer_group(subject_id: str) -> str | None:
    sid = subject_id.lower()

    if sid.startswith("sz"):
        return "SZ"
    if sid.startswith("n"):
        return "HC"

    return None


# =====================================================================
# MAT audit
# =====================================================================
def read_public_mat_summary(path: Path) -> dict:
    """
    Return data-key and matrix shape without changing the released signal.

    The public files may be either:
        channels × samples
    or:
        samples × channels

    Both orientations are accepted only if exactly one dimension is 19.
    """

    info = {
        "file": str(path),
        "format": None,
        "data_key": None,
        "shape": None,
    }

    if h5py.is_hdf5(path):
        info["format"] = "MATLAB_v7.3_HDF5"

        with h5py.File(path, "r") as h:
            if "preprocessed_data" not in h:
                raise ValueError(
                    f"{path}: missing HDF5 dataset "
                    "'preprocessed_data'. "
                    f"Available keys: {list(h.keys())}"
                )

            ds = h["preprocessed_data"]

            if ds.ndim != 2:
                raise ValueError(
                    f"{path}: preprocessed_data must be 2-D, "
                    f"got shape {ds.shape}"
                )

            info["data_key"] = "preprocessed_data"
            info["shape"] = list(ds.shape)

    else:
        info["format"] = "classic_MAT"

        d = loadmat(path)

        if "preprocessed_data" not in d:
            raise ValueError(
                f"{path}: missing variable "
                "'preprocessed_data'. "
                f"Available keys: {list(d.keys())}"
            )

        arr = np.asarray(d["preprocessed_data"])

        if arr.ndim != 2:
            raise ValueError(
                f"{path}: preprocessed_data must be 2-D, "
                f"got shape {arr.shape}"
            )

        info["data_key"] = "preprocessed_data"
        info["shape"] = list(arr.shape)

    return info


def interpret_shape(shape) -> dict:
    """
    Require exactly 19 EEG channels but allow real released duration to vary.

    Returns canonical:
        n_channels
        n_samples
        orientation
        duration_sec
        nominal_300s
    """

    if len(shape) != 2:
        raise ValueError(f"Expected 2-D data, got {shape}")

    d0, d1 = int(shape[0]), int(shape[1])

    if d0 == EXPECTED_CHANNELS and d1 != EXPECTED_CHANNELS:
        n_channels = d0
        n_samples = d1
        orientation = "channels_x_samples"

    elif d1 == EXPECTED_CHANNELS and d0 != EXPECTED_CHANNELS:
        n_channels = d1
        n_samples = d0
        orientation = "samples_x_channels"

    elif d0 == EXPECTED_CHANNELS and d1 == EXPECTED_CHANNELS:
        raise ValueError(
            "Ambiguous 19×19 matrix; cannot identify sample axis."
        )

    else:
        raise ValueError(
            f"Neither dimension is the expected "
            f"{EXPECTED_CHANNELS} channels: shape={shape}"
        )

    if n_samples <= 0:
        raise ValueError(f"Invalid sample count: {n_samples}")

    return {
        "n_channels": n_channels,
        "n_samples": n_samples,
        "orientation": orientation,
        "duration_sec": n_samples / PUBLIC_FS,
        "nominal_300s": n_samples == NOMINAL_SAMPLES,
        "sample_difference_from_nominal": (
            n_samples - NOMINAL_SAMPLES
        ),
    }


# =====================================================================
# Supplementary channel-order evidence audit
# =====================================================================
CHANNEL_LABEL_PATTERN = re.compile(
    r"\b(?:Fp1|Fp2|F7|F3|Fz|F4|F8|"
    r"T3|C3|Cz|C4|T4|T5|P3|Pz|P4|T6|O1|O2)\b"
)


def scan_supplement_for_channel_order(
    supplement_dir: Path,
) -> list[dict]:

    evidence = []

    allowed_suffixes = {
        ".m",
        ".txt",
        ".md",
        ".csv",
        ".py",
        ".json",
    }

    for path in supplement_dir.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in allowed_suffixes:
            continue

        try:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
        except Exception:
            continue

        for line_no, line in enumerate(
            text.splitlines(),
            start=1,
        ):
            labels = CHANNEL_LABEL_PATTERN.findall(line)

            unique_labels = []
            for label in labels:
                if label not in unique_labels:
                    unique_labels.append(label)

            # High bar: do not infer row order from a short montage mention.
            if len(unique_labels) >= 15:
                evidence.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "labels_in_order": unique_labels,
                        "text": line[:1200],
                    }
                )

    return evidence


# =====================================================================
# Main
# =====================================================================
def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--aseeg-dir",
        default="/content/drive/MyDrive/ASEEG",
        help=(
            "Directory containing EC.rar, EO.rar, "
            "and participants info.xlsx"
        ),
    )

    parser.add_argument(
        "--work",
        default=(
            "/content/"
            "CLINICAL_EEG_REVISION_DATA/"
            "ASEEG_R01"
        ),
        help="Temporary extraction directory",
    )

    parser.add_argument(
        "--out",
        default=(
            "/content/drive/MyDrive/"
            "CLINICAL_EEG_REVISION_RESULTS/"
            "R01_ASEEG_PROVENANCE"
        ),
        help="Persistent output directory",
    )

    parser.add_argument(
        "--skip-supplement",
        action="store_true",
        help=(
            "Skip best-effort Nature supplementary-code audit"
        ),
    )

    args = parser.parse_args()

    aseeg_dir = Path(args.aseeg_dir)
    work = Path(args.work)
    out = Path(args.out)

    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    extracted_root = work / "extracted"
    supplement_root = work / "supplementary"

    print("=" * 72)
    print(
        "R01 — ASEEG PUBLIC PROVENANCE AUDIT "
        "(VARIABLE-DURATION SAFE)"
    )
    print("=" * 72)

    print("ASEEG directory:", aseeg_dir)
    print("Working directory:", work)
    print("Output directory:", out)
    print()

    # -----------------------------------------------------------------
    # 1. Required Drive inputs
    # -----------------------------------------------------------------
    inputs = {
        "EC.rar": aseeg_dir / "EC.rar",
        "EO.rar": aseeg_dir / "EO.rar",
        "participants info.xlsx": (
            aseeg_dir / "participants info.xlsx"
        ),
    }

    missing = [
        str(path)
        for path in inputs.values()
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required ASEEG files are missing:\n"
            + "\n".join(missing)
        )

    # -----------------------------------------------------------------
    # 2. Verify exact official archives
    # -----------------------------------------------------------------
    checksum_rows = []

    print("Checking official Zenodo MD5 hashes...")

    for name, path in inputs.items():
        observed = md5sum(path)
        expected = EXPECTED_MD5[name]
        passed = observed.lower() == expected.lower()

        checksum_rows.append(
            {
                "file": name,
                "path": str(path),
                "expected_md5": expected,
                "observed_md5": observed,
                "pass": passed,
            }
        )

        print(
            f"  {name}: "
            f"{'PASS' if passed else 'FAIL'} "
            f"{observed}"
        )

        if not passed:
            raise RuntimeError(
                f"{name} checksum mismatch.\n"
                f"Expected: {expected}\n"
                f"Observed: {observed}"
            )

    pd.DataFrame(checksum_rows).to_csv(
        out / "ASEEG_PUBLIC_CHECKSUMS.csv",
        index=False,
    )

    # -----------------------------------------------------------------
    # 3. Extract official archives if necessary
    # -----------------------------------------------------------------
    for condition in ["EC", "EO"]:

        target = extracted_root / condition

        expected_n = (
            EXPECTED_PUBLIC_COUNTS[(condition, "HC")]
            + EXPECTED_PUBLIC_COUNTS[(condition, "SZ")]
        )

        existing_count = len(
            list(target.rglob("*.mat"))
        )

        if existing_count != expected_n:

            print(
                f"{condition}: extracted MAT count is "
                f"{existing_count}, expected {expected_n}. "
                "Re-extracting..."
            )

            if target.exists():
                shutil.rmtree(target)

            extract_rar(
                inputs[f"{condition}.rar"],
                target,
            )

        final_count = len(
            list(target.rglob("*.mat"))
        )

        if final_count != expected_n:
            raise RuntimeError(
                f"{condition}: expected {expected_n} "
                f"MAT files after extraction, "
                f"got {final_count}"
            )

        print(
            f"{condition}: extraction PASS "
            f"({final_count} MAT files)"
        )

    # -----------------------------------------------------------------
    # 4. Audit all MAT shapes and real durations
    # -----------------------------------------------------------------
    rows = []
    hard_shape_errors = []

    for condition in ["EC", "EO"]:

        for path in sorted(
            (extracted_root / condition).rglob("*.mat")
        ):

            summary = read_public_mat_summary(path)

            participant_id = canonical_subject_id(path)
            group = infer_group(participant_id)

            try:
                interpreted = interpret_shape(
                    summary["shape"]
                )

                row = {
                    "condition": condition,
                    "group": group,
                    "participant_id": participant_id,
                    "file": str(path),
                    "mat_format": summary["format"],
                    "data_key": summary["data_key"],
                    "raw_dim0": int(summary["shape"][0]),
                    "raw_dim1": int(summary["shape"][1]),
                    **interpreted,
                }

                rows.append(row)

            except Exception as exc:

                hard_shape_errors.append(
                    {
                        "condition": condition,
                        "participant_id": participant_id,
                        "file": str(path),
                        "shape": str(summary["shape"]),
                        "error": repr(exc),
                    }
                )

    if hard_shape_errors:
        bad = pd.DataFrame(hard_shape_errors)

        bad.to_csv(
            out / "ASEEG_HARD_SHAPE_ERRORS.csv",
            index=False,
        )

        raise RuntimeError(
            "At least one public MAT file does not have "
            "a valid 19-channel 2-D structure:\n"
            + bad.to_string(index=False)
        )

    inventory = pd.DataFrame(rows)

    inventory.to_csv(
        out / "ASEEG_PUBLIC_FILE_INVENTORY.csv",
        index=False,
    )

    # -----------------------------------------------------------------
    # 5. Verify participant inventory
    # -----------------------------------------------------------------
    if inventory["group"].isna().any():

        bad = inventory.loc[
            inventory["group"].isna(),
            [
                "condition",
                "participant_id",
                "file",
            ],
        ]

        raise RuntimeError(
            "Some released files could not be assigned "
            "to HC/SZ from their public filename:\n"
            + bad.to_string(index=False)
        )

    observed_counts = (
        inventory
        .groupby(["condition", "group"])
        .size()
        .to_dict()
    )

    print()
    print("Observed public inventory:")

    for key, expected in EXPECTED_PUBLIC_COUNTS.items():

        observed = int(
            observed_counts.get(key, 0)
        )

        print(
            f"  {key[0]} {key[1]}: "
            f"{observed} "
            f"(expected {expected})"
        )

        if observed != expected:
            raise RuntimeError(
                f"Inventory mismatch for {key}: "
                f"{observed} != {expected}"
            )

    duplicates = (
        inventory
        .groupby(
            ["condition", "participant_id"]
        )
        .size()
        .reset_index(name="n")
    )

    duplicates = duplicates[
        duplicates["n"] != 1
    ]

    if len(duplicates):
        raise RuntimeError(
            "Duplicate public participant files:\n"
            + duplicates.to_string(index=False)
        )

    # -----------------------------------------------------------------
    # 6. Duration discrepancy audit
    # -----------------------------------------------------------------
    duration_discrepancies = (
        inventory.loc[
            ~inventory["nominal_300s"],
            [
                "condition",
                "group",
                "participant_id",
                "n_channels",
                "n_samples",
                "duration_sec",
                "sample_difference_from_nominal",
                "orientation",
                "file",
            ],
        ]
        .sort_values(
            ["condition", "participant_id"]
        )
        .reset_index(drop=True)
    )

    duration_discrepancies.to_csv(
        out
        / "ASEEG_PUBLIC_DURATION_DISCREPANCIES.csv",
        index=False,
    )

    duration_summary = (
        inventory
        .groupby(
            ["condition", "group"],
            as_index=False,
        )
        .agg(
            n_recordings=("participant_id", "count"),
            nominal_300s_count=("nominal_300s", "sum"),
            min_samples=("n_samples", "min"),
            max_samples=("n_samples", "max"),
            mean_samples=("n_samples", "mean"),
            min_duration_sec=("duration_sec", "min"),
            max_duration_sec=("duration_sec", "max"),
            mean_duration_sec=("duration_sec", "mean"),
        )
    )

    duration_summary.to_csv(
        out / "ASEEG_PUBLIC_DURATION_SUMMARY.csv",
        index=False,
    )

    print()
    print(
        "Public recordings differing from nominal "
        "300 s:",
        len(duration_discrepancies),
    )

    if len(duration_discrepancies):

        print(
            duration_discrepancies[
                [
                    "condition",
                    "participant_id",
                    "n_samples",
                    "duration_sec",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}",
            )
        )

    # This is not a file-corruption error because archive MD5s passed.
    article_release_discrepancy = {
        "article_nominal_statement": {
            "channels": 19,
            "samples": NOMINAL_SAMPLES,
            "duration_sec": NOMINAL_DURATION_SEC,
            "sampling_rate_hz": PUBLIC_FS,
        },
        "archive_md5_verified": True,
        "n_shorter_public_recordings": int(
            len(duration_discrepancies)
        ),
        "shorter_recordings": (
            duration_discrepancies[
                [
                    "condition",
                    "participant_id",
                    "n_samples",
                    "duration_sec",
                ]
            ]
            .to_dict(orient="records")
        ),
        "interpretation": (
            "The downloaded archives match the official "
            "Zenodo MD5 checksums. Therefore these duration "
            "differences are properties of the official public "
            "release and should be reported as a discrepancy "
            "between the nominal article description and the "
            "actual released matrices, not as local file corruption."
        ),
    }

    with (
        out
        / "ARTICLE_VS_PUBLIC_RELEASE_DURATION_AUDIT.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            article_release_discrepancy,
            f,
            indent=2,
        )

    # -----------------------------------------------------------------
    # 7. Preserve participant metadata for R02
    # -----------------------------------------------------------------
    metadata_copy = (
        out / "participants info.xlsx"
    )

    shutil.copy2(
        inputs["participants info.xlsx"],
        metadata_copy,
    )

    # -----------------------------------------------------------------
    # 8. Supplementary code audit for channel order
    # -----------------------------------------------------------------
    supplement_status = {
        "attempted": not args.skip_supplement,
        "downloaded": False,
        "extracted": False,
        "channel_order_candidates": [],
        "error": None,
    }

    if not args.skip_supplement:

        supplement_rar = (
            work
            / (
                "ScientificData_41597_2026_7968_"
                "supplement.rar"
            )
        )

        try:

            if not supplement_rar.is_file():

                print()
                print(
                    "Downloading Scientific Data "
                    "supplementary archive..."
                )

                download_file(
                    SUPPLEMENT_URL,
                    supplement_rar,
                )

            supplement_status[
                "downloaded"
            ] = True

            if supplement_root.exists():
                shutil.rmtree(
                    supplement_root
                )

            extract_rar(
                supplement_rar,
                supplement_root,
            )

            supplement_status[
                "extracted"
            ] = True

            candidates = (
                scan_supplement_for_channel_order(
                    supplement_root
                )
            )

            supplement_status[
                "channel_order_candidates"
            ] = candidates

            print(
                "Supplement channel-order "
                "candidate lines:",
                len(candidates),
            )

        except Exception as exc:

            supplement_status[
                "error"
            ] = repr(exc)

            print(
                "Supplement audit did not complete:",
                repr(exc),
            )

    with (
        out
        / "ASEEG_SUPPLEMENT_CHANNEL_ORDER_AUDIT.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            supplement_status,
            f,
            indent=2,
        )

    # -----------------------------------------------------------------
    # 9. Exact channel-order status
    # -----------------------------------------------------------------
    candidates = supplement_status[
        "channel_order_candidates"
    ]

    channel_status = {
        "n_matrix_channels": EXPECTED_CHANNELS,
        "dataset_montage_statement": (
            "19 scalp electrodes according to "
            "the international 10-20 system"
        ),
        "exact_matrix_row_to_electrode_mapping": None,
        "status": (
            "CANDIDATE_AUTHOR_EVIDENCE_FOUND"
            if candidates
            else "UNVERIFIED"
        ),
        "policy": (
            "Do not replace Ch01..Ch19 with anatomical "
            "electrode names unless an author-provided "
            "source explicitly maps matrix rows to "
            "electrode labels."
        ),
    }

    if candidates:
        channel_status[
            "candidate_author_evidence"
        ] = candidates[:20]

    with (
        out / "CHANNEL_ORDER_STATUS.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            channel_status,
            f,
            indent=2,
        )

    # -----------------------------------------------------------------
    # 10. Auditable public-data provenance
    # -----------------------------------------------------------------
    provenance = {
        "source": {
            "dataset": "ASEEG",
            "zenodo_record": (
                "10.5281/zenodo.18029536"
            ),
            "local_drive_directory": (
                str(aseeg_dir)
            ),
            "official_archive_md5_verified": True,
        },

        "acquisition_reported_by_dataset_authors": {
            "device": "Mitsar EEG system",
            "sampling_rate_hz": 500,
            "scalp_channels": 19,
            "nominal_condition_duration_sec": 300,
            "conditions": ["EC", "EO"],
        },

        "authors_preprocessing_before_public_release": {
            "bandpass_hz": [1, 45],
            "bandpass_filter": (
                "4th-order Butterworth"
            ),
            "notch_hz": 50,
            "downsample_hz": {
                "from": 500,
                "to": 128,
            },
            "ASR": False,
            "ICA": False,
            "automated_bad_channel_removal": False,
            "automated_bad_channel_interpolation": False,
        },

        "public_release_actual": {
            "sampling_rate_hz": PUBLIC_FS,
            "channels": EXPECTED_CHANNELS,
            "EC_recordings": 101,
            "EO_recordings": 97,
            "nominal_samples": NOMINAL_SAMPLES,
            "nominal_duration_sec": NOMINAL_DURATION_SEC,
            "all_recordings_exactly_300s": bool(
                len(duration_discrepancies) == 0
            ),
            "n_duration_discrepancies": int(
                len(duration_discrepancies)
            ),
            "minimum_observed_duration_sec": float(
                inventory["duration_sec"].min()
            ),
            "maximum_observed_duration_sec": float(
                inventory["duration_sec"].max()
            ),
        },

        "native_500_hz_public_status": (
            "NOT_INCLUDED_IN_ZENODO_RECORD_18029536"
        ),

        "revision_policy": {
            "ASEEG_primary_source": (
                "official public 128-Hz release"
            ),
            "use_actual_recording_length_per_file": True,
            "do_not_pad_short_recordings_to_300s": True,
            "do_not_truncate_or_modify_public_files_in_R01": True,
            "true_250_or_500_hz_ablation_possible": False,
            "reason": (
                "A true sampling-rate ablation requires "
                "native 500-Hz data. Upsampling the public "
                "128-Hz release cannot restore information "
                "removed during the authors' downsampling."
            ),
        },

        "duration_discrepancy_report": (
            "ASEEG_PUBLIC_DURATION_DISCREPANCIES.csv"
        ),

        "channel_mapping_status_file": (
            "CHANNEL_ORDER_STATUS.json"
        ),
    }

    with (
        out / "ASEEG_PUBLIC_PROVENANCE.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            provenance,
            f,
            indent=2,
        )

    # -----------------------------------------------------------------
    # 11. Completion status
    # -----------------------------------------------------------------
    status = {
        "status": "COMPLETE",
        "input_directory": str(aseeg_dir),
        "official_archives_md5_verified": True,
        "EC_recordings": 101,
        "EO_recordings": 97,
        "all_recordings_have_19_channels": True,
        "public_sampling_rate_hz": PUBLIC_FS,
        "native_acquisition_sampling_rate_hz": 500,
        "nominal_duration_sec": NOMINAL_DURATION_SEC,
        "n_non_nominal_duration_recordings": int(
            len(duration_discrepancies)
        ),
        "minimum_public_duration_sec": float(
            inventory["duration_sec"].min()
        ),
        "channel_order_status": (
            channel_status["status"]
        ),
    }

    with (
        out / "R01_STATUS.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            status,
            f,
            indent=2,
        )

    print()
    print("=" * 72)
    print("R01 COMPLETE")
    print("=" * 72)
    print(json.dumps(status, indent=2))
    print()
    print("Outputs:", out)


if __name__ == "__main__":
    main()
