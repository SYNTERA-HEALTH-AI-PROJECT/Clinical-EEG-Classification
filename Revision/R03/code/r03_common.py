#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import random
import re
import sys

import numpy as np
import pandas as pd


def stable_seed(*parts) -> int:
    raw = "|".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_seed_all(seed: int, torch_module) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_module.manual_seed(seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)


def ece_score(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    if p.ndim == 1:
        probs = np.column_stack([1.0 - p, p])
    else:
        probs = p

    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (pred == y).astype(float)

    total = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi < 1.0:
            m = (conf >= lo) & (conf < hi)
        else:
            m = (conf >= lo) & (conf <= hi)

        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())

    return float(total)


def binary_metrics(y, p):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        log_loss,
        roc_auc_score,
    )

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)

    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": float(brier_score_loss(y, p)),
        "ece": ece_score(y, p),
        "log_loss": float(log_loss(y, np.column_stack([1-p, p]), labels=[0, 1])),
    }


def multiclass_metrics(y, P):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        log_loss,
        roc_auc_score,
    )

    y = np.asarray(y, dtype=int)
    P = np.asarray(P, dtype=float)
    pred = P.argmax(axis=1)
    Y = np.eye(P.shape[1])[y]

    try:
        auc = float(
            roc_auc_score(
                y,
                P,
                multi_class="ovr",
                average="macro",
                labels=list(range(P.shape[1])),
            )
        )
    except Exception:
        auc = None

    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auroc": auc,
        "brier": float(np.mean(np.sum((P - Y) ** 2, axis=1))),
        "ece": ece_score(y, P),
        "log_loss": float(log_loss(y, P, labels=list(range(P.shape[1])))),
    }


def choose_inner_fold(repeat: int, outer_fold: int) -> int:
    """
    Deterministic pre-test rule.

    R02 generated four inner folds. R03 uses one inner fold as validation for
    each outer fit while rotating the selected fold across repeat/fold pairs.
    The rule does not inspect labels or test performance.
    """
    return 1 + ((int(repeat) + int(outer_fold) - 2) % 4)


def participant_disjoint_roles(r02: Path, dataset: str, repeat: int, outer_fold: int):
    outer = pd.read_csv(r02 / f"{dataset}_outer_10x5.csv")
    inner = pd.read_csv(r02 / f"{dataset}_inner_4fold.csv")

    inner_fold = choose_inner_fold(repeat, outer_fold)

    og = outer[
        (outer["repeat"] == repeat)
        & (outer["outer_fold"] == outer_fold)
    ]

    ig = inner[
        (inner["repeat"] == repeat)
        & (inner["outer_fold"] == outer_fold)
        & (inner["inner_fold"] == inner_fold)
    ]

    train_ids = set(
        ig.loc[ig["split"] == "inner_train", "participant_id"].astype(str)
    )
    val_ids = set(
        ig.loc[ig["split"] == "inner_val", "participant_id"].astype(str)
    )
    test_ids = set(
        og.loc[og["split"] == "outer_test", "participant_id"].astype(str)
    )

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Unexpected participant overlap in R02 manifests.")

    if not train_ids or not val_ids or not test_ids:
        raise RuntimeError("Empty train/val/test participant group.")

    return train_ids, val_ids, test_ids, inner_fold


def window_role_indices(
    n_windows: int,
    protocol: str,
    dataset: str,
    repeat: int,
    outer_fold: int,
    participant_id: str,
    purge_overlap_boundary: bool,
):
    """
    Window/time-block arms.

    Five fixed test blocks are cycled across outer_fold=1..5.
    One neighbouring block is validation, leaving three blocks for training.
    Therefore each repeat reconstructs a 5-fold test coverage of every recording.

    random_window:
        windows are assigned to five random blocks.

    time_block:
        contiguous temporal blocks. Boundaries are slightly jittered by repeat
        while preserving order. For 50%-overlap ASEEG windows, one window on
        each side of each boundary is dropped to prevent direct shared-sample
        leakage across roles.
    """

    if n_windows < 10:
        raise ValueError(f"{participant_id}: too few windows ({n_windows}).")

    test_block = (outer_fold - 1) % 5
    val_block = outer_fold % 5

    if protocol == "random_window":
        rng = np.random.default_rng(
            stable_seed("random_window", dataset, repeat, participant_id)
        )
        perm = rng.permutation(n_windows)
        block = np.empty(n_windows, dtype=np.int8)
        block[perm] = np.arange(n_windows, dtype=np.int64) % 5
        keep = np.ones(n_windows, dtype=bool)

    elif protocol == "time_block":
        rng = np.random.default_rng(
            stable_seed("time_block", dataset, repeat, participant_id)
        )

        nominal = np.asarray([0.2, 0.4, 0.6, 0.8], dtype=float)
        jitter = rng.uniform(-0.02, 0.02, size=4)
        frac = np.sort(nominal + jitter)

        # Keep boundaries well separated.
        frac[0] = np.clip(frac[0], 0.15, 0.25)
        frac[1] = np.clip(frac[1], 0.35, 0.45)
        frac[2] = np.clip(frac[2], 0.55, 0.65)
        frac[3] = np.clip(frac[3], 0.75, 0.85)

        bounds = np.rint(frac * n_windows).astype(int)
        bounds = np.clip(bounds, 1, n_windows - 1)

        if len(np.unique(bounds)) != 4:
            bounds = np.rint(nominal * n_windows).astype(int)

        block = np.digitize(
            np.arange(n_windows, dtype=np.int64),
            bounds,
            right=False,
        ).astype(np.int8)

        keep = np.ones(n_windows, dtype=bool)

        if purge_overlap_boundary:
            # With 50%-overlap 1-s windows, the pair touching each boundary
            # shares raw samples across blocks. Drop both.
            for b in bounds:
                for ix in (b - 1, b):
                    if 0 <= ix < n_windows:
                        keep[ix] = False

    else:
        raise ValueError(protocol)

    role = np.full(n_windows, "train", dtype="U5")
    role[block == val_block] = "val"
    role[block == test_block] = "test"
    role[~keep] = "drop"

    return {
        "train": np.flatnonzero(role == "train"),
        "val": np.flatnonzero(role == "val"),
        "test": np.flatnonzero(role == "test"),
        "drop": np.flatnonzero(role == "drop"),
    }
