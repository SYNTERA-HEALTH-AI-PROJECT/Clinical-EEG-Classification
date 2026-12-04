#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from r03_common import binary_metrics, multiclass_metrics


TASKS = {
    "ASEEG_EC": 2,
    "ASEEG_EO": 2,
    "ADFTD_BINARY": 2,
    "ADFTD_THREECLASS": 3,
}

PROTOCOLS = [
    "random_window",
    "time_block",
    "participant_disjoint",
]

SEEDS = [2026, 2027, 2028]


def save_both(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        out_dir / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
    )

    # Required manuscript-ready vector/container output.
    fig.savefig(
        out_dir / f"{stem}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def get_metrics(df, nclasses):
    if nclasses == 2:
        if "mean_probability" in df.columns:
            return binary_metrics(
                df["label"],
                df["mean_probability"],
            )

        return binary_metrics(
            df["y_true"],
            df["p1"],
        )

    P = df[
        [f"p{k}" for k in range(nclasses)]
    ].to_numpy()

    return multiclass_metrics(
        df["y_true"],
        P,
    )


def load_fold_prediction(run_dir: Path, dataset: str):
    p = run_dir / "test_subject_predictions.csv"

    if not p.is_file():
        return None

    d = pd.read_csv(p)

    # Harmonise ASEEG/ADFTD prediction column names.
    if dataset.startswith("ASEEG_"):
        q = pd.DataFrame(
            {
                "participant_id": d["participant_id"].astype(str),
                "y_true": d["label"].astype(int),
                "n_windows": d["n_windows"].astype(int),
                "p0": 1.0 - d["mean_probability"].astype(float),
                "p1": d["mean_probability"].astype(float),
            }
        )
        return q

    return d[
        [
            "participant_id",
            "y_true",
            "n_windows",
            *[
                c
                for c in d.columns
                if c.startswith("p") and c[1:].isdigit()
            ],
        ]
    ].copy()


def combine_repeat_seed(
    runs: Path,
    dataset: str,
    protocol: str,
    repeat: int,
    seed: int,
    nclasses: int,
):
    fold_frames = []

    for fold in range(1, 6):
        run_dir = (
            runs
            / dataset
            / protocol
            / f"repeat{repeat:02d}"
            / f"fold{fold}"
            / f"seed{seed}"
        )

        d = load_fold_prediction(
            run_dir,
            dataset,
        )

        if d is None:
            return None

        d["fold"] = fold

        fold_frames.append(d)

    allp = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    prob_cols = [
        f"p{k}"
        for k in range(nclasses)
    ]

    if protocol == "participant_disjoint":
        if allp["participant_id"].duplicated().any():
            raise RuntimeError(
                f"{dataset}: participant-disjoint OOF duplicate "
                f"repeat={repeat}, seed={seed}"
            )

        combined = allp.drop(columns="fold").copy()

    else:
        # Each of five folds tests a distinct window/time block. Recombine
        # block-level subject predictions using the number of tested windows.
        rows = []

        for sid, g in allp.groupby(
            "participant_id",
            sort=True,
        ):
            w = g["n_windows"].to_numpy(dtype=float)

            if np.any(w <= 0):
                raise RuntimeError("Non-positive test-window count.")

            row = {
                "participant_id": sid,
                "y_true": int(g["y_true"].iloc[0]),
                "n_windows": int(w.sum()),
            }

            for c in prob_cols:
                row[c] = float(
                    np.average(
                        g[c],
                        weights=w,
                    )
                )

            rows.append(row)

        combined = pd.DataFrame(rows)

    combined["dataset"] = dataset
    combined["protocol"] = protocol
    combined["repeat"] = repeat
    combined["seed"] = seed

    return combined


def unit_metrics(df, nclasses):
    P = df[
        [f"p{k}" for k in range(nclasses)]
    ].to_numpy()

    if nclasses == 2:
        return binary_metrics(
            df["y_true"],
            P[:, 1],
        )

    return multiclass_metrics(
        df["y_true"],
        P,
    )


def participant_cluster_bootstrap(
    units,
    nclasses,
    metric,
    draws,
    rng,
):
    if not units:
        raise ValueError("No units.")

    ids = sorted(
        units[0]["participant_id"].astype(str).tolist()
    )

    for d in units:
        if set(d["participant_id"].astype(str)) != set(ids):
            raise RuntimeError(
                "Participant set mismatch across repeated units."
            )

    values = []

    indexed = [
        d.set_index("participant_id")
        for d in units
    ]

    for _ in range(draws):
        sample = rng.choice(
            ids,
            size=len(ids),
            replace=True,
        )

        unit_values = []

        for d in indexed:
            q = d.loc[sample].reset_index()
            unit_values.append(
                unit_metrics(
                    q,
                    nclasses,
                )[metric]
            )

        values.append(
            float(np.mean(unit_values))
        )

    return (
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    )


def paired_gap_bootstrap(
    leaky_units,
    participant_units,
    nclasses,
    metric,
    draws,
    rng,
):
    if len(leaky_units) != len(participant_units):
        raise RuntimeError("Paired unit count mismatch.")

    pairs = []

    for a, b in zip(
        leaky_units,
        participant_units,
    ):
        if (
            int(a["repeat"].iloc[0]) != int(b["repeat"].iloc[0])
            or int(a["seed"].iloc[0]) != int(b["seed"].iloc[0])
        ):
            raise RuntimeError("Repeat/seed pair mismatch.")

        ids = sorted(
            set(a["participant_id"])
            & set(b["participant_id"])
        )

        if set(ids) != set(a["participant_id"]) or set(ids) != set(b["participant_id"]):
            raise RuntimeError("Participant pair mismatch.")

        pairs.append(
            (
                a.set_index("participant_id"),
                b.set_index("participant_id"),
                ids,
            )
        )

    ids = pairs[0][2]

    point_diffs = []

    for a, b, _ in pairs:
        aa = a.loc[ids].reset_index()
        bb = b.loc[ids].reset_index()

        point_diffs.append(
            unit_metrics(aa, nclasses)[metric]
            - unit_metrics(bb, nclasses)[metric]
        )

    boot = []

    for _ in range(draws):
        sample = rng.choice(
            ids,
            size=len(ids),
            replace=True,
        )

        diffs = []

        for a, b, pair_ids in pairs:
            if set(pair_ids) != set(ids):
                raise RuntimeError("Participant IDs differ across paired units.")

            aa = a.loc[sample].reset_index()
            bb = b.loc[sample].reset_index()

            diffs.append(
                unit_metrics(aa, nclasses)[metric]
                - unit_metrics(bb, nclasses)[metric]
            )

        boot.append(
            float(np.mean(diffs))
        )

    return {
        "gap_mean": float(np.mean(point_diffs)),
        "gap_sd_repeat_seed": float(np.std(point_diffs, ddof=1)),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "n_repeat_seed_units": len(point_diffs),
    }


def plot_headline_metric(headline, metric, ylabel, stem, fig_dir):
    tasks = list(TASKS)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 8),
        constrained_layout=True,
    )

    axes = axes.ravel()

    for ax, task in zip(axes, tasks):
        d = headline[
            headline["dataset"] == task
        ].copy()

        d = d.set_index("protocol").loc[PROTOCOLS].reset_index()

        x = np.arange(len(d))

        y = d[metric].to_numpy()

        lo = d[f"{metric}_ci_low"].to_numpy()
        hi = d[f"{metric}_ci_high"].to_numpy()

        ax.errorbar(
            x,
            y,
            yerr=np.vstack([y - lo, hi - y]),
            fmt="o",
            capsize=4,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            ["Random window", "Time block", "Participant"],
            rotation=15,
        )
        ax.set_title(task)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)

    save_both(
        fig,
        fig_dir,
        stem,
    )


def plot_gap(gaps, metric, ylabel, stem, fig_dir):
    tasks = list(TASKS)

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    labels = []
    x = []
    y = []
    lo = []
    hi = []

    pos = 0

    for task in tasks:
        for protocol in [
            "random_window",
            "time_block",
        ]:
            r = gaps[
                (gaps["dataset"] == task)
                & (gaps["protocol"] == protocol)
                & (gaps["metric"] == metric)
            ]

            if len(r) != 1:
                continue

            row = r.iloc[0]

            labels.append(
                f"{task}\n{protocol.replace('_', ' ')}"
            )
            x.append(pos)
            y.append(row["gap_mean"])
            lo.append(row["ci_low"])
            hi.append(row["ci_high"])

            pos += 1

    x = np.asarray(x)
    y = np.asarray(y)
    lo = np.asarray(lo)
    hi = np.asarray(hi)

    ax.errorbar(
        x,
        y,
        yerr=np.vstack([y - lo, hi - y]),
        fmt="o",
        capsize=4,
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=35,
        ha="right",
    )
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)

    save_both(
        fig,
        fig_dir,
        stem,
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=5000)

    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    fig_dir = a.out / "figures"

    units = []
    metric_rows = []

    for dataset, nclasses in TASKS.items():
        for protocol in PROTOCOLS:
            for repeat in range(1, 11):
                for seed in SEEDS:
                    d = combine_repeat_seed(
                        a.runs,
                        dataset,
                        protocol,
                        repeat,
                        seed,
                        nclasses,
                    )

                    if d is None:
                        continue

                    units.append(d)

                    m = unit_metrics(
                        d,
                        nclasses,
                    )

                    metric_rows.append(
                        {
                            "dataset": dataset,
                            "protocol": protocol,
                            "repeat": repeat,
                            "seed": seed,
                            **m,
                        }
                    )

    if not metric_rows:
        raise RuntimeError("No complete repeat×seed R03 units found.")

    metrics = pd.DataFrame(metric_rows)

    metrics.to_csv(
        a.out / "R03_repeat_seed_metrics.csv",
        index=False,
    )

    all_predictions = pd.concat(
        units,
        ignore_index=True,
    )

    all_predictions.to_csv(
        a.out / "R03_repeat_seed_participant_predictions.csv",
        index=False,
    )

    rng = np.random.default_rng(260303)

    headline_rows = []

    for dataset, nclasses in TASKS.items():
        for protocol in PROTOCOLS:
            current = [
                d
                for d in units
                if d["dataset"].iloc[0] == dataset
                and d["protocol"].iloc[0] == protocol
            ]

            if not current:
                continue

            sub = metrics[
                (metrics["dataset"] == dataset)
                & (metrics["protocol"] == protocol)
            ]

            row = {
                "dataset": dataset,
                "protocol": protocol,
                "n_repeat_seed_units": len(current),
            }

            for metric in [
                "accuracy",
                "balanced_accuracy",
                "auroc",
                "macro_f1",
                "brier",
                "ece",
            ]:
                row[metric] = float(
                    sub[metric].mean()
                )

                lo, hi = participant_cluster_bootstrap(
                    current,
                    nclasses,
                    metric,
                    a.bootstrap,
                    rng,
                )

                row[f"{metric}_ci_low"] = lo
                row[f"{metric}_ci_high"] = hi

            headline_rows.append(row)

    headline = pd.DataFrame(
        headline_rows
    )

    headline.to_csv(
        a.out / "R03_headline_metrics_cluster_bootstrap.csv",
        index=False,
    )

    gap_rows = []

    for dataset, nclasses in TASKS.items():
        participant_units = sorted(
            [
                d
                for d in units
                if d["dataset"].iloc[0] == dataset
                and d["protocol"].iloc[0] == "participant_disjoint"
            ],
            key=lambda x: (
                int(x["repeat"].iloc[0]),
                int(x["seed"].iloc[0]),
            ),
        )

        for protocol in [
            "random_window",
            "time_block",
        ]:
            leaky_units = sorted(
                [
                    d
                    for d in units
                    if d["dataset"].iloc[0] == dataset
                    and d["protocol"].iloc[0] == protocol
                ],
                key=lambda x: (
                    int(x["repeat"].iloc[0]),
                    int(x["seed"].iloc[0]),
                ),
            )

            if not leaky_units or not participant_units:
                continue

            for metric in [
                "accuracy",
                "auroc",
            ]:
                result = paired_gap_bootstrap(
                    leaky_units,
                    participant_units,
                    nclasses,
                    metric,
                    a.bootstrap,
                    rng,
                )

                gap_rows.append(
                    {
                        "dataset": dataset,
                        "protocol": protocol,
                        "reference": "participant_disjoint",
                        "metric": metric,
                        **result,
                    }
                )

    gaps = pd.DataFrame(
        gap_rows
    )

    gaps.to_csv(
        a.out / "R03_leakage_gaps_cluster_bootstrap.csv",
        index=False,
    )

    # ------------------------------------------------------------
    # Manuscript-ready figures: ALWAYS PNG + PDF.
    # ------------------------------------------------------------
    if set(PROTOCOLS).issubset(set(headline["protocol"])):
        plot_headline_metric(
            headline,
            "accuracy",
            "Participant-level accuracy",
            "R03_F01_split_protocol_accuracy",
            fig_dir,
        )

        plot_headline_metric(
            headline,
            "auroc",
            "Participant-level AUROC",
            "R03_F02_split_protocol_auroc",
            fig_dir,
        )

    if len(gaps):
        plot_gap(
            gaps,
            "accuracy",
            "Accuracy gap vs participant-disjoint",
            "R03_F03_leakage_gap_accuracy",
            fig_dir,
        )

        plot_gap(
            gaps,
            "auroc",
            "AUROC gap vs participant-disjoint",
            "R03_F04_leakage_gap_auroc",
            fig_dir,
        )

    status = {
        "status": "COMPLETE_REPORT",
        "bootstrap_draws": a.bootstrap,
        "gap_definition": (
            "random-window/time-block metric minus participant-disjoint metric"
        ),
        "figures": {
            "policy": "Every manuscript-candidate figure saved as both PNG and PDF.",
            "directory": str(fig_dir),
        },
    }

    (a.out / "R03_STATUS.json").write_text(
        json.dumps(status, indent=2),
        encoding="utf-8",
    )

    print()
    print("HEADLINE:")
    print(headline.to_string(index=False))
    print()
    print("LEAKAGE GAPS:")
    print(gaps.to_string(index=False))
    print()
    print("Figures:", fig_dir)


if __name__ == "__main__":
    main()
