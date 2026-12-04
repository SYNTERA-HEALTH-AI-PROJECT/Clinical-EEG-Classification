#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import itertools
import json
import subprocess
import sys


ASEEG_ROOTS = {
    "ASEEG_EC": Path("/content/drive/MyDrive/ASEEG_MTDNET_PHASE2/all_windows"),
    "ASEEG_EO": Path("/content/drive/MyDrive/ASEEG_EO_FULL_V5/WORK/01_all_windows"),
}


def is_complete(path: Path) -> bool:
    p = path / "run_metrics.json"

    if not p.is_file():
        return False

    try:
        return json.loads(
            p.read_text(encoding="utf-8")
        ).get("status") == "COMPLETE"

    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "ASEEG_EC",
            "ASEEG_EO",
            "ADFTD_BINARY",
            "ADFTD_THREECLASS",
        ],
    )
    ap.add_argument(
        "--protocols",
        nargs="+",
        default=[
            "random_window",
            "time_block",
            "participant_disjoint",
        ],
    )
    ap.add_argument(
        "--repeats",
        nargs="+",
        type=int,
        default=list(range(1, 11)),
    )
    ap.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[2026, 2027, 2028],
    )

    ap.add_argument("--r02", type=Path, required=True)
    ap.add_argument("--input-audit", type=Path, required=True)
    ap.add_argument("--official-repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)

    a = ap.parse_args()

    code_dir = Path(__file__).resolve().parent

    adftd_index = (
        a.input_audit
        / "R03_ADFTD_CROP_INDEX.csv"
    )

    if any(ds.startswith("ADFTD_") for ds in a.datasets):
        if not adftd_index.is_file():
            raise FileNotFoundError(adftd_index)

    combos = list(
        itertools.product(
            a.datasets,
            a.protocols,
            a.repeats,
            a.folds,
            a.seeds,
        )
    )

    for k, (dataset, protocol, repeat, fold, seed) in enumerate(combos, start=1):
        run_dir = (
            a.out
            / dataset
            / protocol
            / f"repeat{repeat:02d}"
            / f"fold{fold}"
            / f"seed{seed}"
        )

        if is_complete(run_dir):
            print(
                f"[{k}/{len(combos)}] SKIP complete:",
                dataset,
                protocol,
                repeat,
                fold,
                seed,
                flush=True,
            )
            continue

        run_dir.mkdir(parents=True, exist_ok=True)

        if dataset in ASEEG_ROOTS:
            script = code_dir / "r03_train_aseeg.py"

            cmd = [
                sys.executable,
                "-u",
                str(script),
                "--dataset",
                dataset,
                "--protocol",
                protocol,
                "--repeat",
                str(repeat),
                "--fold",
                str(fold),
                "--seed",
                str(seed),
                "--root",
                str(ASEEG_ROOTS[dataset]),
                "--r02",
                str(a.r02),
                "--official-repo",
                str(a.official_repo),
                "--out",
                str(run_dir),
                "--epochs",
                "30",
                "--windows-per-participant",
                "64",
                "--batch-size",
                "128",
                "--lr",
                "0.0005",
            ]

        else:
            script = code_dir / "r03_train_adftd.py"

            cmd = [
                sys.executable,
                "-u",
                str(script),
                "--task",
                dataset,
                "--protocol",
                protocol,
                "--repeat",
                str(repeat),
                "--fold",
                str(fold),
                "--seed",
                str(seed),
                "--index",
                str(adftd_index),
                "--r02",
                str(a.r02),
                "--official-repo",
                str(a.official_repo),
                "--out",
                str(run_dir),
                "--epochs",
                "80",
                "--batch-size",
                "256",
                "--lr",
                "0.0005",
                "--num-workers",
                "2",
            ]

        print(
            f"[{k}/{len(combos)}] RUN:",
            dataset,
            protocol,
            f"repeat={repeat}",
            f"fold={fold}",
            f"seed={seed}",
            flush=True,
        )

        subprocess.run(
            cmd,
            check=True,
        )

    print("R03 launcher COMPLETE.")


if __name__ == "__main__":
    main()
