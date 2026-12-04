#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
R02 — Repeated nested participant-level splits (v2 robust)

Fixes two issues in the first revision:
1) OpenNeuro ds004504 encodes Group as:
       A = Alzheimer disease
       F = Frontotemporal dementia
       C = Healthy control
   These codes are now mapped explicitly to AD / FTD / HC.

2) diagnosis × sex stratification is used when feasible.
   If a composite stratum has fewer members than the requested number
   of folds, the script falls back to diagnosis-only stratification
   for that split level and records the fallback in the audit output.

Outputs:
- 10 × 5 repeated OUTER participant folds
- 4-fold INNER tuning partitions inside each outer-training set
- 3 model seeds per outer fold
- audit tables for metadata, strata, fold sizes, and fallback use
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


# =====================================================================
# Fixed revision design
# =====================================================================
N_REPEATS = 10
N_OUTER = 5
N_INNER = 4
BASE_SEED = 260100
MODEL_SEEDS = [2026, 2027, 2028]


# =====================================================================
# Generic helpers
# =====================================================================
def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Case-insensitive exact/fuzzy column lookup."""
    lower = {str(c).strip().lower(): c for c in df.columns}

    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]

    for c in df.columns:
        lc = str(c).strip().lower()
        for cand in candidates:
            if cand.lower() in lc:
                return c

    return None


def norm_sex(v) -> str:
    if pd.isna(v):
        return "UNK"

    s = str(v).strip().lower()

    male = {
        "m", "male", "man", "1", "masculine"
    }
    female = {
        "f", "female", "woman", "0", "feminine"
    }

    if s in male or s.startswith("male"):
        return "M"

    if s in female or s.startswith("female"):
        return "F"

    return "UNK"


def norm_dx(v) -> str:
    """
    Normalize diagnostic labels across ASEEG and ADFTD.

    OpenNeuro ds004504 official Group codes:
      A -> Alzheimer disease
      F -> Frontotemporal dementia
      C -> Healthy control
    """
    if pd.isna(v):
        return "UNK"

    s = str(v).strip().upper()

    # ---------------------------------------------------------
    # Exact OpenNeuro ds004504 codes
    # ---------------------------------------------------------
    if s == "A":
        return "AD"

    if s == "F":
        return "FTD"

    if s == "C":
        return "HC"

    # ---------------------------------------------------------
    # Other common forms
    # ---------------------------------------------------------
    if s in {
        "AD",
        "ALZHEIMER",
        "ALZHEIMERS",
        "ALZHEIMER'S",
        "ALZHEIMER DISEASE",
        "ALZHEIMER DISEASE GROUP",
        "ALZHEIMER'S DISEASE",
    }:
        return "AD"

    if "ALZ" in s:
        return "AD"

    if s in {
        "FTD",
        "FRONTOTEMPORAL DEMENTIA",
        "FRONTOTEMPORAL DEMENTIA GROUP",
    }:
        return "FTD"

    if "FRONTOTEMP" in s:
        return "FTD"

    if s in {
        "HC",
        "CN",
        "CONTROL",
        "CONTROLS",
        "NORMAL",
        "HEALTHY",
        "HEALTHY CONTROL",
        "HEALTHY GROUP",
    }:
        return "HC"

    if "HEALTH" in s or "CONTROL" in s:
        return "HC"

    if s in {
        "SZ",
        "SCZ",
        "SCHIZOPHRENIA",
    }:
        return "SZ"

    if "SCHIZ" in s:
        return "SZ"

    return s


def print_metadata_audit(name: str, df: pd.DataFrame) -> None:
    print()
    print("=" * 72)
    print("METADATA AUDIT:", name)
    print("=" * 72)
    print("Rows:", len(df))
    print("Unique participants:", df["participant_id"].nunique())
    print()
    print("Diagnosis:")
    print(df["diagnosis"].value_counts(dropna=False).to_string())
    print()
    print("Sex:")
    print(df["sex"].value_counts(dropna=False).to_string())

    if len(df):
        print()
        print("Diagnosis × sex:")
        print(
            pd.crosstab(
                df["diagnosis"],
                df["sex"],
                dropna=False,
            ).to_string()
        )


# =====================================================================
# ASEEG metadata
# =====================================================================
def aseeg_from_corrected_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    idc = find_col(
        df,
        [
            "participant_id",
            "subject_id",
            "participant",
            "subject",
            "id",
        ],
    )

    dxc = find_col(
        df,
        [
            "diagnosis",
            "group",
            "label",
            "class",
        ],
    )

    sexc = find_col(
        df,
        [
            "sex",
            "gender",
        ],
    )

    if idc is None or dxc is None or sexc is None:
        raise ValueError(
            "Corrected ASEEG manifest lacks required columns.\n"
            f"Columns: {df.columns.tolist()}\n"
            f"Detected id={idc}, diagnosis={dxc}, sex={sexc}"
        )

    out = pd.DataFrame(
        {
            "participant_id": (
                df[idc]
                .astype(str)
                .str.strip()
                .str.replace(" ", "", regex=False)
                .str.lower()
            ),
            "diagnosis": df[dxc].map(norm_dx),
            "sex": df[sexc].map(norm_sex),
        }
    )

    out = out.drop_duplicates(
        subset=["participant_id"]
    ).reset_index(drop=True)

    return out


def aseeg_from_excel(path: Path) -> pd.DataFrame:
    """
    Fallback parser for the official ASEEG workbook.

    Prefer the corrected private manifest when it already exists.
    """
    sheets = pd.read_excel(
        path,
        sheet_name=None,
    )

    rows = []

    for sheet_index, (sheet, df) in enumerate(
        sheets.items()
    ):
        idc = find_col(
            df,
            [
                "subject_id",
                "participant_id",
                "subject",
                "participant",
                "id",
                "number",
                "no",
            ],
        )

        sexc = find_col(
            df,
            [
                "sex",
                "gender",
            ],
        )

        if idc is None or sexc is None:
            continue

        sn = sheet.lower()

        if "sz" in sn or "schiz" in sn:
            dx = "SZ"

        elif (
            "hc" in sn
            or "normal" in sn
            or "control" in sn
        ):
            dx = "HC"

        else:
            # Official workbook convention used in the prior audit:
            # first sheet SZ, second sheet HC.
            if sheet_index == 0:
                dx = "SZ"
            elif sheet_index == 1:
                dx = "HC"
            else:
                continue

        for _, row in df.iterrows():
            raw = row[idc]

            if pd.isna(raw):
                continue

            m = re.search(
                r"(\d+)",
                str(raw),
            )

            if not m:
                continue

            num = int(m.group(1))

            participant_id = (
                f"sz{num}"
                if dx == "SZ"
                else f"n{num}"
            )

            rows.append(
                {
                    "participant_id": participant_id,
                    "diagnosis": dx,
                    "sex": norm_sex(row[sexc]),
                }
            )

    out = (
        pd.DataFrame(rows)
        .drop_duplicates("participant_id")
        .reset_index(drop=True)
    )

    if len(out) != 101:
        raise RuntimeError(
            "Expected 101 ASEEG participants from workbook, "
            f"got {len(out)}"
        )

    return out


# =====================================================================
# ADFTD metadata
# =====================================================================
def adftd_from_participants(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
    )

    idc = find_col(
        df,
        [
            "participant_id",
            "subject_id",
            "participant",
        ],
    )

    dxc = find_col(
        df,
        [
            "group",
            "diagnosis",
            "diagnostic",
            "label",
            "class",
        ],
    )

    sexc = find_col(
        df,
        [
            "gender",
            "sex",
        ],
    )

    agec = find_col(
        df,
        [
            "age",
        ],
    )

    mmsec = find_col(
        df,
        [
            "mmse",
        ],
    )

    if idc is None or dxc is None:
        raise ValueError(
            "ADFTD participants.tsv missing participant/group columns.\n"
            f"Columns: {df.columns.tolist()}\n"
            f"Detected id={idc}, group={dxc}"
        )

    out = pd.DataFrame(
        {
            "participant_id": (
                df[idc]
                .astype(str)
                .str.strip()
            ),
            "diagnosis_raw": (
                df[dxc]
                .astype(str)
                .str.strip()
            ),
            "diagnosis": df[dxc].map(norm_dx),
            "sex": (
                df[sexc].map(norm_sex)
                if sexc is not None
                else "UNK"
            ),
        }
    )

    if agec is not None:
        out["age"] = pd.to_numeric(
            df[agec],
            errors="coerce",
        )

    if mmsec is not None:
        out["mmse"] = pd.to_numeric(
            df[mmsec],
            errors="coerce",
        )

    # ---------------------------------------------------------
    # Strict audit of official ds004504 coding
    # ---------------------------------------------------------
    raw_values = sorted(
        out["diagnosis_raw"]
        .dropna()
        .unique()
        .tolist()
    )

    print()
    print(
        "ADFTD raw Group values:",
        raw_values,
    )

    accepted = {"AD", "FTD", "HC"}

    unknown = sorted(
        set(out["diagnosis"])
        - accepted
    )

    if unknown:
        bad = (
            out.loc[
                ~out["diagnosis"].isin(
                    list(accepted)
                ),
                [
                    "participant_id",
                    "diagnosis_raw",
                    "diagnosis",
                ],
            ]
            .drop_duplicates()
        )

        raise RuntimeError(
            "Unmapped ADFTD diagnosis values remain:\n"
            + bad.to_string(index=False)
        )

    out = (
        out.drop_duplicates("participant_id")
        .reset_index(drop=True)
    )

    # Official ds004504 totals
    counts = (
        out["diagnosis"]
        .value_counts()
        .to_dict()
    )

    expected = {
        "AD": 36,
        "FTD": 23,
        "HC": 29,
    }

    if counts != expected:
        raise RuntimeError(
            "ADFTD diagnosis counts do not match ds004504.\n"
            f"Observed: {counts}\n"
            f"Expected: {expected}"
        )

    return out


# =====================================================================
# Stratification helpers
# =====================================================================
def make_strata(
    df: pd.DataFrame,
    n_splits: int,
) -> tuple[pd.Series, str, dict]:
    """
    Prefer diagnosis × sex when mathematically feasible.

    If any composite stratum has fewer than n_splits participants,
    fall back to diagnosis-only and record exactly why.
    """

    diagnosis = (
        df["diagnosis"]
        .astype(str)
    )

    sex = (
        df["sex"]
        .astype(str)
    )

    has_unknown_sex = (
        sex.eq("UNK").any()
    )

    composite = (
        diagnosis + "__" + sex
    )

    composite_counts = (
        composite
        .value_counts()
        .sort_index()
        .to_dict()
    )

    diagnosis_counts = (
        diagnosis
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Diagnosis itself must always be feasible.
    min_dx = min(
        diagnosis_counts.values()
    )

    if min_dx < n_splits:
        raise RuntimeError(
            "Diagnosis-level stratification is impossible: "
            f"minimum diagnosis count={min_dx}, "
            f"requested folds={n_splits}, "
            f"counts={diagnosis_counts}"
        )

    composite_feasible = (
        (not has_unknown_sex)
        and min(
            composite_counts.values()
        ) >= n_splits
    )

    if composite_feasible:
        audit = {
            "rule": "diagnosis_x_sex",
            "fallback": False,
            "n_splits": n_splits,
            "diagnosis_counts": diagnosis_counts,
            "composite_counts": composite_counts,
            "reason": None,
        }

        return (
            composite,
            "diagnosis_x_sex",
            audit,
        )

    reasons = []

    if has_unknown_sex:
        reasons.append(
            "unknown_sex_present"
        )

    if composite_counts:
        min_composite = min(
            composite_counts.values()
        )

        if min_composite < n_splits:
            reasons.append(
                "at_least_one_diagnosis_x_sex_"
                f"cell_has_{min_composite}_participants_"
                f"but_{n_splits}_folds_requested"
            )

    audit = {
        "rule": "diagnosis_only",
        "fallback": True,
        "n_splits": n_splits,
        "diagnosis_counts": diagnosis_counts,
        "composite_counts": composite_counts,
        "reason": ";".join(reasons),
    }

    return (
        diagnosis,
        "diagnosis_only",
        audit,
    )


def check_each_fold_has_all_diagnoses(
    split_df: pd.DataFrame,
    fold_col: str,
    split_label: str,
) -> None:

    diagnoses = sorted(
        split_df["diagnosis"].unique()
    )

    test = split_df[
        split_df["split"].eq(
            split_label
        )
    ]

    for fold, g in test.groupby(fold_col):
        present = sorted(
            g["diagnosis"].unique()
        )

        if present != diagnoses:
            raise RuntimeError(
                f"{fold_col}={fold} "
                f"{split_label} missing diagnosis class.\n"
                f"Expected={diagnoses}; present={present}"
            )


# =====================================================================
# Repeated nested CV generation
# =====================================================================
def assign_repeated_outer(
    df: pd.DataFrame,
    dataset: str,
    outdir: Path,
) -> dict:

    df = (
        df.copy()
        .drop_duplicates("participant_id")
        .reset_index(drop=True)
    )

    if len(df) == 0:
        raise RuntimeError(
            f"{dataset}: zero participants"
        )

    print_metadata_audit(
        dataset,
        df,
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the exact participant table used for splitting.
    df.to_csv(
        outdir
        / f"{dataset}_participants_used.csv",
        index=False,
    )

    all_outer = []
    all_inner = []
    audit_rows = []
    fold_balance_rows = []

    # =========================================================
    # Repeated outer CV
    # =========================================================
    for repeat in range(
        1,
        N_REPEATS + 1,
    ):

        outer_strata, outer_rule, outer_audit = (
            make_strata(
                df,
                n_splits=N_OUTER,
            )
        )

        outer_audit_row = {
            "dataset": dataset,
            "repeat": repeat,
            "outer_fold": None,
            "level": "outer",
            **outer_audit,
        }

        # JSON-friendly dictionaries
        outer_audit_row[
            "diagnosis_counts"
        ] = json.dumps(
            outer_audit_row[
                "diagnosis_counts"
            ],
            sort_keys=True,
        )

        outer_audit_row[
            "composite_counts"
        ] = json.dumps(
            outer_audit_row[
                "composite_counts"
            ],
            sort_keys=True,
        )

        audit_rows.append(
            outer_audit_row
        )

        skf = StratifiedKFold(
            n_splits=N_OUTER,
            shuffle=True,
            random_state=(
                BASE_SEED + repeat
            ),
        )

        for outer_fold, (
            train_idx,
            test_idx,
        ) in enumerate(
            skf.split(
                np.zeros(len(df)),
                outer_strata,
            ),
            start=1,
        ):

            outer_train = (
                df.iloc[train_idx]
                .copy()
                .reset_index(drop=True)
            )

            outer_test = (
                df.iloc[test_idx]
                .copy()
                .reset_index(drop=True)
            )

            # ---------------------------------------------
            # Save outer train/test rows
            # ---------------------------------------------
            for split_name, part in [
                (
                    "outer_train",
                    outer_train,
                ),
                (
                    "outer_test",
                    outer_test,
                ),
            ]:

                tmp = part.copy()

                tmp["dataset"] = dataset
                tmp["repeat"] = repeat
                tmp["outer_fold"] = outer_fold
                tmp["outer_stratification"] = (
                    outer_rule
                )
                tmp["split"] = split_name

                all_outer.append(tmp)

            # ---------------------------------------------
            # Outer balance audit
            # ---------------------------------------------
            for split_name, part in [
                (
                    "outer_train",
                    outer_train,
                ),
                (
                    "outer_test",
                    outer_test,
                ),
            ]:

                tab = (
                    part
                    .groupby(
                        [
                            "diagnosis",
                            "sex",
                        ]
                    )
                    .size()
                    .reset_index(
                        name="n"
                    )
                )

                for _, row in tab.iterrows():
                    fold_balance_rows.append(
                        {
                            "dataset": dataset,
                            "repeat": repeat,
                            "outer_fold": outer_fold,
                            "inner_fold": None,
                            "split": split_name,
                            "diagnosis": (
                                row["diagnosis"]
                            ),
                            "sex": row["sex"],
                            "n": int(row["n"]),
                        }
                    )

            # =================================================
            # Nested inner CV ONLY inside outer training set
            # =================================================
            (
                inner_strata,
                inner_rule,
                inner_audit,
            ) = make_strata(
                outer_train,
                n_splits=N_INNER,
            )

            inner_audit_row = {
                "dataset": dataset,
                "repeat": repeat,
                "outer_fold": outer_fold,
                "level": "inner",
                **inner_audit,
            }

            inner_audit_row[
                "diagnosis_counts"
            ] = json.dumps(
                inner_audit_row[
                    "diagnosis_counts"
                ],
                sort_keys=True,
            )

            inner_audit_row[
                "composite_counts"
            ] = json.dumps(
                inner_audit_row[
                    "composite_counts"
                ],
                sort_keys=True,
            )

            audit_rows.append(
                inner_audit_row
            )

            iskf = StratifiedKFold(
                n_splits=N_INNER,
                shuffle=True,
                random_state=(
                    BASE_SEED
                    + 1000 * repeat
                    + outer_fold
                ),
            )

            for inner_fold, (
                inner_train_idx,
                inner_val_idx,
            ) in enumerate(
                iskf.split(
                    np.zeros(
                        len(outer_train)
                    ),
                    inner_strata,
                ),
                start=1,
            ):

                inner_train = (
                    outer_train
                    .iloc[
                        inner_train_idx
                    ]
                    .copy()
                )

                inner_val = (
                    outer_train
                    .iloc[
                        inner_val_idx
                    ]
                    .copy()
                )

                for split_name, part in [
                    (
                        "inner_train",
                        inner_train,
                    ),
                    (
                        "inner_val",
                        inner_val,
                    ),
                ]:

                    tmp = part.copy()

                    tmp["dataset"] = (
                        dataset
                    )
                    tmp["repeat"] = repeat
                    tmp["outer_fold"] = (
                        outer_fold
                    )
                    tmp["inner_fold"] = (
                        inner_fold
                    )
                    tmp[
                        "inner_stratification"
                    ] = inner_rule
                    tmp["split"] = (
                        split_name
                    )

                    all_inner.append(
                        tmp
                    )

                for split_name, part in [
                    (
                        "inner_train",
                        inner_train,
                    ),
                    (
                        "inner_val",
                        inner_val,
                    ),
                ]:

                    tab = (
                        part
                        .groupby(
                            [
                                "diagnosis",
                                "sex",
                            ]
                        )
                        .size()
                        .reset_index(
                            name="n"
                        )
                    )

                    for _, row in (
                        tab.iterrows()
                    ):
                        fold_balance_rows.append(
                            {
                                "dataset": dataset,
                                "repeat": repeat,
                                "outer_fold": outer_fold,
                                "inner_fold": inner_fold,
                                "split": split_name,
                                "diagnosis": row[
                                    "diagnosis"
                                ],
                                "sex": row["sex"],
                                "n": int(
                                    row["n"]
                                ),
                            }
                        )

    outer = pd.concat(
        all_outer,
        ignore_index=True,
    )

    inner = pd.concat(
        all_inner,
        ignore_index=True,
    )

    # =========================================================
    # Leakage validation
    # =========================================================
    for (
        repeat,
        outer_fold,
    ), g in outer.groupby(
        [
            "repeat",
            "outer_fold",
        ]
    ):

        tr = set(
            g.loc[
                g["split"]
                == "outer_train",
                "participant_id",
            ]
        )

        te = set(
            g.loc[
                g["split"]
                == "outer_test",
                "participant_id",
            ]
        )

        overlap = tr & te

        if overlap:
            raise RuntimeError(
                f"{dataset}: OUTER leakage "
                f"repeat={repeat}, "
                f"fold={outer_fold}: "
                f"{sorted(overlap)}"
            )

        if tr | te != set(
            df["participant_id"]
        ):
            raise RuntimeError(
                f"{dataset}: outer train+test "
                "does not reproduce full participant set."
            )

    for (
        repeat,
        outer_fold,
        inner_fold,
    ), g in inner.groupby(
        [
            "repeat",
            "outer_fold",
            "inner_fold",
        ]
    ):

        tr = set(
            g.loc[
                g["split"]
                == "inner_train",
                "participant_id",
            ]
        )

        va = set(
            g.loc[
                g["split"]
                == "inner_val",
                "participant_id",
            ]
        )

        overlap = tr & va

        if overlap:
            raise RuntimeError(
                f"{dataset}: INNER leakage "
                f"repeat={repeat}, "
                f"outer={outer_fold}, "
                f"inner={inner_fold}: "
                f"{sorted(overlap)}"
            )

    # =========================================================
    # Persist split manifests
    # =========================================================
    outer_path = (
        outdir
        / f"{dataset}_outer_10x5.csv"
    )

    inner_path = (
        outdir
        / f"{dataset}_inner_4fold.csv"
    )

    outer.to_csv(
        outer_path,
        index=False,
    )

    inner.to_csv(
        inner_path,
        index=False,
    )

    # =========================================================
    # Model seed manifest
    # =========================================================
    model_rows = []

    for repeat in range(
        1,
        N_REPEATS + 1,
    ):
        for outer_fold in range(
            1,
            N_OUTER + 1,
        ):
            for seed in MODEL_SEEDS:
                model_rows.append(
                    {
                        "dataset": dataset,
                        "repeat": repeat,
                        "outer_fold": outer_fold,
                        "model_seed": seed,
                        "outer_test_locked": True,
                    }
                )

    pd.DataFrame(
        model_rows
    ).to_csv(
        outdir
        / (
            f"{dataset}_"
            "model_seed_manifest.csv"
        ),
        index=False,
    )

    # =========================================================
    # Stratification audit
    # =========================================================
    audit_df = pd.DataFrame(
        audit_rows
    )

    audit_df.to_csv(
        outdir
        / (
            f"{dataset}_"
            "stratification_audit.csv"
        ),
        index=False,
    )

    balance_df = pd.DataFrame(
        fold_balance_rows
    )

    balance_df.to_csv(
        outdir
        / (
            f"{dataset}_"
            "fold_balance_audit.csv"
        ),
        index=False,
    )

    # =========================================================
    # Summary
    # =========================================================
    outer_fallbacks = int(
        (
            (
                audit_df["level"]
                == "outer"
            )
            & audit_df["fallback"]
        ).sum()
    )

    inner_fallbacks = int(
        (
            (
                audit_df["level"]
                == "inner"
            )
            & audit_df["fallback"]
        ).sum()
    )

    summary = {
        "dataset": dataset,
        "n_participants": int(
            df["participant_id"]
            .nunique()
        ),
        "diagnosis_counts": (
            df["diagnosis"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "sex_counts": (
            df["sex"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "diagnosis_x_sex_counts": (
            df.groupby(
                [
                    "diagnosis",
                    "sex",
                ]
            )
            .size()
            .to_dict()
        ),
        "outer_repeats": N_REPEATS,
        "outer_folds": N_OUTER,
        "inner_folds": N_INNER,
        "model_seeds": MODEL_SEEDS,
        "planned_outer_models": (
            N_REPEATS
            * N_OUTER
            * len(MODEL_SEEDS)
        ),
        "outer_diagnosis_x_sex_fallback_count": (
            outer_fallbacks
        ),
        "inner_diagnosis_x_sex_fallback_count": (
            inner_fallbacks
        ),
        "outer_manifest": (
            outer_path.name
        ),
        "inner_manifest": (
            inner_path.name
        ),
    }

    # JSON cannot directly serialize tuple keys.
    summary[
        "diagnosis_x_sex_counts"
    ] = {
        f"{dx}__{sex}": int(n)
        for (dx, sex), n in summary[
            "diagnosis_x_sex_counts"
        ].items()
    }

    (
        outdir
        / f"{dataset}_split_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        dataset,
        "COMPLETE"
    )

    print(
        "Outer diagnosis×sex fallbacks:",
        outer_fallbacks,
    )

    print(
        "Inner diagnosis×sex fallbacks:",
        inner_fallbacks,
    )

    return summary


# =====================================================================
# Main
# =====================================================================
def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--r01",
        required=True,
        help=(
            "Directory containing R01 provenance "
            "outputs and public ASEEG metadata copy"
        ),
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Output directory",
    )

    parser.add_argument(
        "--corrected-aseeg-manifest",
        default="",
        help=(
            "Preferred corrected ASEEG participant manifest"
        ),
    )

    parser.add_argument(
        "--adftd-participants",
        default="",
        help=(
            "OpenNeuro ds004504 participants.tsv"
        ),
    )

    args = parser.parse_args()

    r01 = Path(args.r01)
    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================================================
    # ASEEG
    # =========================================================
    corrected = (
        Path(
            args.corrected_aseeg_manifest
        )
        if args.corrected_aseeg_manifest
        else None
    )

    if (
        corrected is not None
        and corrected.is_file()
    ):

        aseeg = aseeg_from_corrected_csv(
            corrected
        )

        aseeg_metadata_source = str(
            corrected
        )

    else:

        xlsx = (
            r01
            / "participants info.xlsx"
        )

        if not xlsx.is_file():
            raise FileNotFoundError(
                xlsx
            )

        aseeg = aseeg_from_excel(
            xlsx
        )

        aseeg_metadata_source = str(
            xlsx
        )

    print_metadata_audit(
        "ASEEG FULL METADATA",
        aseeg,
    )

    inv_path = (
        r01
        / "ASEEG_PUBLIC_FILE_INVENTORY.csv"
    )

    if not inv_path.is_file():
        raise FileNotFoundError(
            inv_path
        )

    inv = pd.read_csv(
        inv_path
    )

    ec_ids = set(
        inv.loc[
            inv["condition"] == "EC",
            "participant_id",
        ]
        .astype(str)
        .str.lower()
    )

    eo_ids = set(
        inv.loc[
            inv["condition"] == "EO",
            "participant_id",
        ]
        .astype(str)
        .str.lower()
    )

    if len(ec_ids) != 101:
        raise RuntimeError(
            f"Expected 101 EC IDs, "
            f"got {len(ec_ids)}"
        )

    if len(eo_ids) != 97:
        raise RuntimeError(
            f"Expected 97 EO IDs, "
            f"got {len(eo_ids)}"
        )

    aseeg_ids = set(
        aseeg["participant_id"]
        .astype(str)
        .str.lower()
    )

    missing_ec_metadata = (
        ec_ids - aseeg_ids
    )

    if missing_ec_metadata:
        raise RuntimeError(
            "ASEEG metadata missing EC participants:\n"
            + "\n".join(
                sorted(
                    missing_ec_metadata
                )
            )
        )

    summaries = {}

    summaries[
        "ASEEG_EC"
    ] = assign_repeated_outer(
        aseeg[
            aseeg["participant_id"]
            .isin(ec_ids)
        ].copy(),
        "ASEEG_EC",
        out,
    )

    summaries[
        "ASEEG_EO"
    ] = assign_repeated_outer(
        aseeg[
            aseeg["participant_id"]
            .isin(eo_ids)
        ].copy(),
        "ASEEG_EO",
        out,
    )

    # Common EC+EO participant set.
    common_ids = (
        ec_ids & eo_ids
    )

    summaries[
        "ASEEG_COMMON_EC_EO"
    ] = assign_repeated_outer(
        aseeg[
            aseeg["participant_id"]
            .isin(common_ids)
        ].copy(),
        "ASEEG_COMMON_EC_EO",
        out,
    )

    # =========================================================
    # ADFTD
    # =========================================================
    adftd_source = None

    if args.adftd_participants:

        ad_path = Path(
            args.adftd_participants
        )

        if not ad_path.is_file():
            raise FileNotFoundError(
                ad_path
            )

        adftd_source = str(
            ad_path
        )

        ad = adftd_from_participants(
            ad_path
        )

        print_metadata_audit(
            "ADFTD FULL METADATA",
            ad,
        )

        binary = ad[
            ad["diagnosis"].isin(
                [
                    "HC",
                    "AD",
                ]
            )
        ].copy()

        threeclass = ad[
            ad["diagnosis"].isin(
                [
                    "HC",
                    "AD",
                    "FTD",
                ]
            )
        ].copy()

        # Exact expected task sizes.
        if len(binary) != 65:
            raise RuntimeError(
                "ADFTD binary must contain "
                f"65 participants; got {len(binary)}"
            )

        if len(threeclass) != 88:
            raise RuntimeError(
                "ADFTD three-class must contain "
                f"88 participants; got {len(threeclass)}"
            )

        summaries[
            "ADFTD_BINARY"
        ] = assign_repeated_outer(
            binary,
            "ADFTD_BINARY",
            out,
        )

        summaries[
            "ADFTD_THREECLASS"
        ] = assign_repeated_outer(
            threeclass,
            "ADFTD_THREECLASS",
            out,
        )

    # =========================================================
    # Global revision index
    # =========================================================
    index = {
        "status": "COMPLETE",
        "aseeg_metadata_source": (
            aseeg_metadata_source
        ),
        "adftd_metadata_source": (
            adftd_source
        ),
        "design": {
            "unit": "participant",
            "outer_repeats": N_REPEATS,
            "outer_folds": N_OUTER,
            "inner_folds": N_INNER,
            "model_seeds": MODEL_SEEDS,
            "preferred_stratification": (
                "diagnosis_x_sex"
            ),
            "fallback_rule": (
                "diagnosis_only when diagnosis×sex "
                "cell counts are insufficient for "
                "the requested fold count"
            ),
            "outer_test_rule": (
                "outer test participants are never "
                "used for checkpoint selection or "
                "hyperparameter tuning"
            ),
        },
        "datasets": summaries,
    }

    (
        out
        / "REPEATED_SPLIT_INDEX.json"
    ).write_text(
        json.dumps(
            index,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 72)
    print("R02 COMPLETE")
    print("=" * 72)
    print(
        json.dumps(
            index,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
