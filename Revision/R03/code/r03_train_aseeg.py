#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import json
import random
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from r03_common import (
    binary_metrics,
    model_seed_all,
    participant_disjoint_roles,
    sha256,
    window_role_indices,
)


def load_subject(root: Path, sid: str):
    p = root / "subjects" / f"{sid}.npz"

    with np.load(p, allow_pickle=False) as z:
        X = z["X"].astype(np.float32)
        starts = z["starts"].astype(np.int64)

        if "label" in z:
            label = int(np.asarray(z["label"]).item())
        else:
            label = int(str(sid).startswith("sz"))

    if X.ndim != 3 or tuple(X.shape[1:]) != (19, 128):
        raise RuntimeError(f"{p}: invalid X shape {X.shape}")

    if len(X) != len(starts):
        raise RuntimeError(f"{p}: X/starts mismatch")

    if not np.isfinite(X).all():
        raise RuntimeError(f"{p}: non-finite values")

    return X, starts, label


def train_stats(root, roles, train_ids, seed):
    rng = np.random.default_rng(seed)

    sums = np.zeros(19, dtype=np.float64)
    ss = np.zeros(19, dtype=np.float64)
    n = 0

    for sid in train_ids:
        X, _, _ = load_subject(root, sid)
        idx = roles[sid]["train"]

        if len(idx) == 0:
            continue

        chosen = rng.choice(
            idx,
            min(len(idx), 200),
            replace=False,
        )

        x = X[chosen].astype(np.float64)

        sums += x.sum(axis=(0, 2))
        ss += np.square(x).sum(axis=(0, 2))
        n += len(x) * 128

    if n == 0:
        raise RuntimeError("No training samples for ASEEG normalization.")

    mu = sums / n
    sd = np.maximum(
        np.sqrt(np.maximum(ss / n - mu**2, 1e-12)),
        1e-6,
    )

    return mu.astype(np.float32), sd.astype(np.float32)


def normalize(x, mu, sd):
    return np.clip(
        (x - mu[None, :, None]) / sd[None, :, None],
        -12,
        12,
    ).astype(np.float32)


def make_roles(dataset, protocol, root, r02, repeat, fold, participant_ids):
    roles = {}

    if protocol == "participant_disjoint":
        train_ids, val_ids, test_ids, inner_fold = participant_disjoint_roles(
            r02,
            dataset,
            repeat,
            fold,
        )

        for sid in participant_ids:
            X, _, _ = load_subject(root, sid)
            n = len(X)

            roles[sid] = {
                "train": np.arange(n, dtype=int) if sid in train_ids else np.array([], dtype=int),
                "val": np.arange(n, dtype=int) if sid in val_ids else np.array([], dtype=int),
                "test": np.arange(n, dtype=int) if sid in test_ids else np.array([], dtype=int),
                "drop": np.array([], dtype=int),
            }

        return roles, sorted(train_ids), sorted(val_ids), sorted(test_ids), inner_fold

    for sid in participant_ids:
        X, _, _ = load_subject(root, sid)
        roles[sid] = window_role_indices(
            n_windows=len(X),
            protocol=protocol,
            dataset=dataset,
            repeat=repeat,
            outer_fold=fold,
            participant_id=sid,
            purge_overlap_boundary=True,
        )

    # In window/time-block arms every participant contributes to all roles.
    ids = sorted(participant_ids)
    return roles, ids, ids, ids, None


def predict_subjects(
    model,
    root,
    roles,
    participants,
    role,
    mu,
    sd,
    device,
    batch,
):
    import torch

    rows = []
    model.eval()

    with torch.inference_mode():
        for sid in participants:
            idx = roles[sid][role]

            if len(idx) == 0:
                continue

            X, starts, label = load_subject(root, sid)

            probs = []

            for pos in range(0, len(idx), batch):
                chunk = idx[pos : pos + batch]

                xx = torch.from_numpy(
                    normalize(
                        X[chunk],
                        mu,
                        sd,
                    )
                ).to(device)

                p = torch.softmax(
                    model(xx),
                    dim=1,
                )[:, 1]

                probs.append(
                    p.cpu().numpy()
                )

            p = np.concatenate(probs)

            rows.append(
                {
                    "participant_id": sid,
                    "label": label,
                    "n_windows": int(len(p)),
                    "mean_probability": float(p.mean()),
                    "majority_probability": float((p >= 0.5).mean()),
                }
            )

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--dataset", choices=["ASEEG_EC", "ASEEG_EO"], required=True)
    ap.add_argument(
        "--protocol",
        choices=["random_window", "time_block", "participant_disjoint"],
        required=True,
    )
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--r02", type=Path, required=True)
    ap.add_argument("--official-repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--windows-per-participant", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)

    a = ap.parse_args()

    import torch
    import torch.nn.functional as F

    a.out.mkdir(parents=True, exist_ok=True)

    model_file = a.official_repo / "src" / "model.py"
    if not model_file.is_file():
        raise FileNotFoundError(model_file)

    sys.path.insert(0, str(model_file.parent))
    from model import RNN_EEG

    model_seed_all(a.seed, torch)

    sm = pd.read_csv(a.root / "subject_manifest.csv")

    if "subject_id" not in sm.columns:
        raise RuntimeError("ASEEG subject_manifest.csv missing subject_id.")

    participant_ids = sm["subject_id"].astype(str).tolist()

    roles, train_ids, val_ids, test_ids, inner_fold = make_roles(
        a.dataset,
        a.protocol,
        a.root,
        a.r02,
        a.repeat,
        a.fold,
        participant_ids,
    )

    mu, sd = train_stats(
        a.root,
        roles,
        train_ids,
        a.seed,
    )

    np.savez(
        a.out / "train_norm.npz",
        mean=mu,
        std=sd,
        train_subjects=np.asarray(train_ids, dtype="U32"),
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = RNN_EEG(
        in_nch=19,
        first_layer_ch=64,
        lstm_nch=16,
        post_lin_weights=[16],
        out_nch=2,
    ).to(device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=a.lr,
        weight_decay=1e-8,
    )

    sched = torch.optim.lr_scheduler.ExponentialLR(
        opt,
        gamma=0.98,
    )

    rng = np.random.default_rng(a.seed)

    best = -1.0
    best_epoch = 0
    history = []

    # Resume-safe, ASEEG-style checkpoint payload.
    resume_path = a.out / "resume.pt"

    if resume_path.is_file():
        state = torch.load(
            resume_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.bit_generator.state = state["np_rng"]
        random.setstate(state["py_rng"])
        torch.set_rng_state(torch.as_tensor(state["torch_rng"], dtype=torch.uint8).cpu())

        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([torch.as_tensor(s, dtype=torch.uint8).cpu() for s in state["cuda_rng"]])

        best = float(state["best"])
        best_epoch = int(state["best_epoch"])
        history = state["history"]
        start_epoch = int(state["epoch"]) + 1

        print("RESUME from epoch", start_epoch, flush=True)

    else:
        start_epoch = 1

    for epoch in range(start_epoch, a.epochs + 1):
        model.train()

        draws = []

        for sid in train_ids:
            idx = roles[sid]["train"]

            if len(idx) == 0:
                continue

            chosen = rng.choice(
                idx,
                size=a.windows_per_participant,
                replace=len(idx) < a.windows_per_participant,
            )

            draws.extend(
                (sid, int(ix))
                for ix in chosen
            )

        rng.shuffle(draws)

        cache = {}
        losses = []

        for pos in range(0, len(draws), a.batch_size):
            chunk = draws[pos : pos + a.batch_size]

            if len(chunk) < 2:
                continue

            xs = []
            ys = []

            for sid, ix in chunk:
                if sid not in cache:
                    cache[sid] = load_subject(
                        a.root,
                        sid,
                    )[0]

                xs.append(cache[sid][ix])
                ys.append(int(str(sid).startswith("sz")))

            xx = torch.from_numpy(
                normalize(
                    np.stack(xs),
                    mu,
                    sd,
                )
            ).to(device)

            yy = torch.tensor(
                ys,
                dtype=torch.long,
                device=device,
            )

            opt.zero_grad(set_to_none=True)

            loss = F.cross_entropy(
                model(xx),
                yy,
            )

            loss.backward()
            opt.step()

            losses.append(float(loss.item()))

        sched.step()

        val = predict_subjects(
            model,
            a.root,
            roles,
            val_ids,
            "val",
            mu,
            sd,
            device,
            a.batch_size,
        )

        vm = binary_metrics(
            val["label"],
            val["mean_probability"],
        )

        score = vm["balanced_accuracy"]

        history.append(
            {
                "dataset": a.dataset,
                "protocol": a.protocol,
                "repeat": a.repeat,
                "fold": a.fold,
                "seed": a.seed,
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_subject_balanced_accuracy": score,
                "val_subject_accuracy": vm["accuracy"],
                "val_subject_auroc": vm["auroc"],
                "lr": opt.param_groups[0]["lr"],
            }
        )

        if score > best + 1e-12:
            best = score
            best_epoch = epoch

            # Same key convention used by prior ASEEG Phase3/EO models.
            torch.save(
                {
                    "state": model.state_dict(),
                    "epoch": epoch,
                    "fold": a.fold,
                    "official_model_sha256": sha256(model_file),
                },
                a.out / "best.pt",
            )

        pd.DataFrame(history).to_csv(
            a.out / "training_history.csv",
            index=False,
        )

        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch,
                "best": best,
                "best_epoch": best_epoch,
                "history": history,
                "np_rng": rng.bit_generator.state,
                "py_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
            },
            resume_path,
        )

        print(
            a.dataset,
            a.protocol,
            f"repeat={a.repeat}",
            f"fold={a.fold}",
            f"seed={a.seed}",
            f"epoch={epoch}",
            f"valBAC={score:.4f}",
            f"best={best:.4f}",
            flush=True,
        )

    ck = torch.load(
        a.out / "best.pt",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        ck["state"]
    )

    test = predict_subjects(
        model,
        a.root,
        roles,
        test_ids,
        "test",
        mu,
        sd,
        device,
        a.batch_size,
    )

    test["dataset"] = a.dataset
    test["protocol"] = a.protocol
    test["repeat"] = a.repeat
    test["fold"] = a.fold
    test["seed"] = a.seed
    test["best_epoch"] = int(ck["epoch"])

    test.to_csv(
        a.out / "test_subject_predictions.csv",
        index=False,
    )

    tm = binary_metrics(
        test["label"],
        test["mean_probability"],
    )

    role_counts = {
        role: int(
            sum(
                len(roles[sid][role])
                for sid in participant_ids
            )
        )
        for role in ["train", "val", "test", "drop"]
    }

    report = {
        "status": "COMPLETE",
        "dataset": a.dataset,
        "protocol": a.protocol,
        "repeat": a.repeat,
        "fold": a.fold,
        "seed": a.seed,
        "selected_inner_fold": inner_fold,
        "recipe_source": (
            "pre-review ASEEG Phase3/EO recipe: 30 epochs, "
            "64 sampled windows per training participant per epoch, "
            "train-role channel normalization, no augmentation"
        ),
        "checkpoint_format": {
            "file": "best.pt",
            "model_state_key": "state",
        },
        "best_epoch": int(ck["epoch"]),
        "window_role_counts": role_counts,
        "participant_role_counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "test_metrics": tm,
        "official_model_sha256": sha256(model_file),
        "test_used_for_selection": False,
    }

    (a.out / "run_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    resume_path.unlink(missing_ok=True)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
