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
    multiclass_metrics,
    participant_disjoint_roles,
    sha256,
    window_role_indices,
)


def task_spec(task):
    if task == "ADFTD_BINARY":
        return {
            "classes": ["HC", "AD"],
            "nclasses": 2,
            "allowed": ["HC", "AD"],
            "label_col": "binary_label",
        }

    if task == "ADFTD_THREECLASS":
        return {
            "classes": ["HC", "FTD", "AD"],
            "nclasses": 3,
            "allowed": ["HC", "FTD", "AD"],
            "label_col": "threeclass_label",
        }

    raise ValueError(task)


def make_role_table(index, task, protocol, r02, repeat, fold):
    spec = task_spec(task)

    d = index[
        index["diagnosis"].isin(spec["allowed"])
    ].copy()

    d["label"] = d[spec["label_col"]].astype(int)

    if protocol == "participant_disjoint":
        train_ids, val_ids, test_ids, inner_fold = participant_disjoint_roles(
            r02,
            task,
            repeat,
            fold,
        )

        def participant_role(sid):
            if sid in train_ids:
                return "train"
            if sid in val_ids:
                return "val"
            if sid in test_ids:
                return "test"
            raise RuntimeError(f"{sid}: absent from participant split")

        d["role"] = d["participant_id"].map(participant_role)

        return d, sorted(train_ids), sorted(val_ids), sorted(test_ids), inner_fold

    role_parts = []

    for sid, g in d.groupby("participant_id", sort=True):
        g = g.sort_values("segment_index").copy()

        role_ix = window_role_indices(
            n_windows=len(g),
            protocol=protocol,
            dataset=task,
            repeat=repeat,
            outer_fold=fold,
            participant_id=sid,
            purge_overlap_boundary=False,
        )

        role = np.full(len(g), "drop", dtype="U5")

        for name in ["train", "val", "test"]:
            role[role_ix[name]] = name

        g["role"] = role

        role_parts.append(g)

    d = pd.concat(role_parts, ignore_index=True)

    ids = sorted(d["participant_id"].unique())

    return d, ids, ids, ids, None


def crop_normalize(x):
    x = np.asarray(x, dtype=np.float32).copy()

    if x.shape != (19, 500):
        raise RuntimeError(f"Expected ADFTD crop (19,500), got {x.shape}")

    if not np.isfinite(x).all():
        raise RuntimeError("Non-finite ADFTD crop.")

    # EXACT pre-review Phase14/15 normalization.
    x = x - x.mean(axis=1, keepdims=True)

    sd = float(x.std())
    x = x / (sd if sd >= 1e-8 else 1.0)

    return np.ascontiguousarray(x, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--task",
        required=True,
        choices=["ADFTD_BINARY", "ADFTD_THREECLASS"],
    )
    ap.add_argument(
        "--protocol",
        required=True,
        choices=["random_window", "time_block", "participant_disjoint"],
    )
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--r02", type=Path, required=True)
    ap.add_argument("--official-repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)

    # Exact pre-review ADFTD recipe.
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--num-workers", type=int, default=2)

    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    a.out.mkdir(parents=True, exist_ok=True)

    model_file = a.official_repo / "src" / "model.py"
    if not model_file.is_file():
        raise FileNotFoundError(model_file)

    sys.path.insert(0, str(model_file.parent))
    from model import RNN_EEG

    model_seed_all(a.seed, torch)

    spec = task_spec(a.task)

    index = pd.read_csv(a.index)

    role_df, train_ids, val_ids, test_ids, inner_fold = make_role_table(
        index,
        a.task,
        a.protocol,
        a.r02,
        a.repeat,
        a.fold,
    )

    class CropDataset(Dataset):
        def __init__(self, frame, augment=False):
            self.frame = frame.reset_index(drop=True)
            self.augment = augment

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, i):
            r = self.frame.iloc[i]

            x = np.load(
                r.crop_path,
                allow_pickle=False,
            )

            x = crop_normalize(x)

            # EXACT pre-review Phase14/15 augmentation.
            if self.augment:
                if random.random() > 0.5:
                    x = np.flip(x, axis=1).copy()

                if random.random() > 0.5:
                    np.random.shuffle(x)

                if random.random() > 0.5:
                    ix = np.random.choice(
                        np.arange(500),
                        replace=False,
                        size=100,
                    )
                    x[:, ix] = 0

            return (
                torch.from_numpy(np.ascontiguousarray(x)),
                int(r.label),
                str(r.participant_id),
            )

    def loader(frame, augment=False, shuffle=False):
        kw = {
            "batch_size": a.batch_size,
            "shuffle": shuffle,
            "num_workers": a.num_workers,
            "pin_memory": torch.cuda.is_available(),
            "drop_last": shuffle,
        }

        if a.num_workers > 0:
            kw.update(
                persistent_workers=True,
                prefetch_factor=2,
            )

        return DataLoader(
            CropDataset(frame, augment),
            **kw,
        )

    tr = role_df[role_df["role"] == "train"].reset_index(drop=True)
    va = role_df[role_df["role"] == "val"].reset_index(drop=True)
    te = role_df[role_df["role"] == "test"].reset_index(drop=True)

    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        raise RuntimeError("Empty ADFTD train/val/test role.")

    tr_loader = loader(tr, augment=True, shuffle=True)
    va_loader = loader(va)
    te_loader = loader(te)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = RNN_EEG(
        in_nch=19,
        first_layer_ch=64,
        lstm_nch=16,
        post_lin_weights=[16],
        out_nch=spec["nclasses"],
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

    def predict_subject(dl):
        model.eval()

        rows = []

        with torch.inference_mode():
            for x, y, sid in dl:
                P = torch.softmax(
                    model(x.to(device)),
                    dim=1,
                ).cpu().numpy()

                for si, yi, pi in zip(
                    sid,
                    y.numpy(),
                    P,
                ):
                    row = {
                        "participant_id": str(si),
                        "y_true": int(yi),
                    }

                    for k in range(spec["nclasses"]):
                        row[f"p{k}"] = float(pi[k])

                    rows.append(row)

        seg = pd.DataFrame(rows)

        agg_spec = {
            "y_true": ("y_true", "first"),
            "n_windows": ("y_true", "size"),
        }

        for k in range(spec["nclasses"]):
            agg_spec[f"p{k}"] = (f"p{k}", "mean")

        q = (
            seg.groupby("participant_id", sort=True)
            .agg(**agg_spec)
            .reset_index()
        )

        return q

    history = []
    best_primary = -1.0
    best_secondary = -1.0
    start_epoch = 1

    resume = a.out / "resume_state.pt"

    if resume.is_file():
        st = torch.load(
            resume,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])

        history = st["history"]
        best_primary = float(st["best_primary"])
        best_secondary = float(st["best_secondary"])
        start_epoch = int(st["epoch"]) + 1

        random.setstate(st["py_rng"])
        np.random.set_state(st["np_rng"])
        torch.set_rng_state(st["torch_rng"].cpu())

        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([torch.as_tensor(s, dtype=torch.uint8).cpu() for s in st["cuda_rng"]])

        print("RESUME from epoch", start_epoch, flush=True)

    for epoch in range(start_epoch, a.epochs + 1):
        model.train()

        loss_sum = 0.0
        seen = 0

        for x, y, _ in tr_loader:
            opt.zero_grad(set_to_none=True)

            z = model(x.to(device))
            loss = F.cross_entropy(
                z,
                y.to(device),
            )

            loss.backward()
            opt.step()

            loss_sum += float(loss.item()) * len(y)
            seen += len(y)

        sched.step()

        val = predict_subject(
            va_loader
        )

        probs = val[
            [f"p{k}" for k in range(spec["nclasses"])]
        ].to_numpy()

        if spec["nclasses"] == 2:
            vm = binary_metrics(
                val["y_true"],
                probs[:, 1],
            )
        else:
            vm = multiclass_metrics(
                val["y_true"],
                probs,
            )

        # EXACT pre-review ADFTD checkpoint rule:
        # macro-F1, then balanced accuracy as tie-break.
        primary = vm["macro_f1"]
        secondary = vm["balanced_accuracy"]

        history.append(
            {
                "task": a.task,
                "protocol": a.protocol,
                "repeat": a.repeat,
                "fold": a.fold,
                "seed": a.seed,
                "epoch": epoch,
                "train_loss": loss_sum / max(seen, 1),
                "val_subject_macro_f1": primary,
                "val_subject_balanced_accuracy": secondary,
                "val_subject_accuracy": vm["accuracy"],
                "val_subject_auroc": vm["auroc"],
                "lr": opt.param_groups[0]["lr"],
            }
        )

        improved = (
            primary > best_primary + 1e-12
            or (
                abs(primary - best_primary) <= 1e-12
                and secondary > best_secondary + 1e-12
            )
        )

        if improved:
            best_primary = primary
            best_secondary = secondary

            # Same ADFTD checkpoint payload convention used before review.
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_subject": vm,
                    "official_model_sha256": sha256(model_file),
                },
                a.out / "best_subject_val.pt",
            )

        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
            },
            a.out / "last.pt",
        )

        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_primary": best_primary,
                "best_secondary": best_secondary,
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
            },
            resume,
        )

        pd.DataFrame(history).to_csv(
            a.out / "training_history.csv",
            index=False,
        )

        print(
            a.task,
            a.protocol,
            f"repeat={a.repeat}",
            f"fold={a.fold}",
            f"seed={a.seed}",
            f"epoch={epoch}",
            f"valF1={primary:.4f}",
            f"valBAcc={secondary:.4f}",
            flush=True,
        )

    ck = torch.load(
        a.out / "best_subject_val.pt",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        ck["model"]
    )

    test = predict_subject(
        te_loader
    )

    test["task"] = a.task
    test["protocol"] = a.protocol
    test["repeat"] = a.repeat
    test["fold"] = a.fold
    test["seed"] = a.seed
    test["best_epoch"] = int(ck["epoch"])

    test.to_csv(
        a.out / "test_subject_predictions.csv",
        index=False,
    )

    probs = test[
        [f"p{k}" for k in range(spec["nclasses"])]
    ].to_numpy()

    if spec["nclasses"] == 2:
        tm = binary_metrics(
            test["y_true"],
            probs[:, 1],
        )
    else:
        tm = multiclass_metrics(
            test["y_true"],
            probs,
        )

    report = {
        "status": "COMPLETE",
        "task": a.task,
        "protocol": a.protocol,
        "repeat": a.repeat,
        "fold": a.fold,
        "seed": a.seed,
        "selected_inner_fold": inner_fold,
        "recipe_source": (
            "pre-review ADFTD Phase14/15 recipe: 80 epochs, "
            "segment-level shuffled DataLoader, per-crop mean/global-SD normalization, "
            "time reversal p=0.5, electrode shuffle p=0.5, time-mask p=0.5"
        ),
        "checkpoint_rule": (
            "validation participant macro-F1; "
            "balanced-accuracy tie-break"
        ),
        "checkpoint_format": {
            "file": "best_subject_val.pt",
            "model_state_key": "model",
        },
        "windows": {
            "train": int(len(tr)),
            "val": int(len(va)),
            "test": int(len(te)),
        },
        "participants": {
            "train": int(tr["participant_id"].nunique()),
            "val": int(va["participant_id"].nunique()),
            "test": int(te["participant_id"].nunique()),
        },
        "test_metrics": tm,
        "official_model_sha256": sha256(model_file),
        "test_used_for_selection": False,
    }

    (a.out / "run_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    resume.unlink(missing_ok=True)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
