#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import zipfile
import tempfile
import io
import json
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

DPI = 300
DRIVE = Path("/content/drive/MyDrive")
RESULTS = DRIVE / "ASEEG_PIPELINE_RESULTS"
OUT = RESULTS / "PAPER_FIGURES"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Generic helpers
# ------------------------------------------------------------
def save_both(fig, stem: str):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf

def png_to_both(src: Path, stem: str):
    img = plt.imread(str(src))
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(max(w / DPI, 3.0), max(h / DPI, 2.2)), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    save_both(fig, stem)

def find_one(patterns, roots=None):
    if roots is None:
        roots = [RESULTS, DRIVE]
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for pattern in patterns:
            hits.extend(root.rglob(pattern))
    hits = [p for p in hits if p.is_file()]
    if not hits:
        raise FileNotFoundError(f"Could not find any of: {patterns}")
    # Prefer ASEEG_PIPELINE_RESULTS, then shorter paths.
    hits = sorted(hits, key=lambda p: (0 if RESULTS in p.parents else 1, len(p.parts), str(p)))
    return hits[0]

def find_zip(names):
    return find_one(names, roots=[RESULTS, DRIVE])

def zip_member(zip_path: Path, suffixes):
    suffixes = list(suffixes)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for suffix in suffixes:
            for n in names:
                if n.endswith(suffix):
                    return n
    raise FileNotFoundError(f"{zip_path}: none of members {suffixes} found")

def read_csv_from_zip(zip_path: Path, suffixes):
    member = zip_member(zip_path, suffixes)
    with zipfile.ZipFile(zip_path) as z:
        return pd.read_csv(io.BytesIO(z.read(member)))

def read_json_file(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def extract_png_from_zip(zip_path: Path, suffixes):
    member = zip_member(zip_path, suffixes)
    tmp = Path(tempfile.mkdtemp(prefix="paperfig_"))
    with zipfile.ZipFile(zip_path) as z:
        z.extract(member, tmp)
    return tmp / member

# ------------------------------------------------------------
# Fig01 — Study workflow
# ------------------------------------------------------------
def fig01_workflow():
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, title, body):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.4, facecolor="0.96", edgecolor="0.15"
        )
        ax.add_patch(patch)
        ax.text(x+w/2, y+h*0.76, title, ha="center", va="center",
                fontsize=12, fontweight="bold")
        ax.text(x+w/2, y+h*0.39, body, ha="center", va="center",
                fontsize=9.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="->", mutation_scale=14, linewidth=1.4
        ))

    ax.text(0.5, 0.95, "Leakage-controlled subject-level EEG evaluation workflow",
            ha="center", va="center", fontsize=15, fontweight="bold")

    box(0.03, 0.60, 0.20, 0.24, "Datasets",
        "ASEEG EC / EO\nADFTD public derivatives\nparticipant metadata")
    box(0.28, 0.60, 0.20, 0.24, "Preparation + QC",
        "metadata audit\nwindow generation\nstrict QC / guard")
    box(0.53, 0.60, 0.20, 0.24, "MTDNet",
        "participant-disjoint folds\ntrain-only normalization\nvalidation checkpointing")
    box(0.78, 0.60, 0.19, 0.24, "Subject inference",
        "mean / majority pooling\nbalanced metrics\nROC / confusion")
    box(0.16, 0.18, 0.22, 0.24, "Quality analyses",
        "retention audit\nquality proxy\nquality-aware pooling")
    box(0.43, 0.18, 0.22, 0.24, "Sensitivity",
        "segment deletion\nmean replacement\ncircular shift")
    box(0.70, 0.18, 0.22, 0.24, "Interpretability",
        "SHAP\nrank stability\nparameters + MFLOPs")

    arrow(0.23, 0.72, 0.28, 0.72)
    arrow(0.48, 0.72, 0.53, 0.72)
    arrow(0.73, 0.72, 0.78, 0.72)
    arrow(0.63, 0.60, 0.27, 0.42)
    arrow(0.63, 0.60, 0.54, 0.42)
    arrow(0.63, 0.60, 0.81, 0.42)

    save_both(fig, "Fig01_methods_workflow")

# ------------------------------------------------------------
# Fig02 — ASEEG EC protocol comparison
# ------------------------------------------------------------
def locate_metric_json(required_parent_names):
    hits = []
    for p in DRIVE.rglob("metrics.json"):
        parts = set(p.parts)
        if all(name in parts for name in required_parent_names):
            hits.append(p)
    if not hits:
        raise FileNotFoundError(f"metrics.json not found for {required_parent_names}")
    return sorted(hits, key=lambda p: len(p.parts))[0]

def metric_row(name, obj):
    m = obj["mean_probability"]
    return {
        "Protocol": name,
        "Accuracy": 100*m["accuracy"],
        "Balanced accuracy": 100*m["balanced_accuracy"],
        "Macro-F1": 100*m["macro_f1"],
        "AUROC": 100*m["auroc"],
    }

def grouped_metric_plot(df, title, stem):
    metrics = ["Accuracy", "Balanced accuracy", "Macro-F1", "AUROC"]
    x = np.arange(len(df))
    width = 0.18
    fig = plt.figure(figsize=(9, 5.3))
    ax = fig.add_subplot(111)
    for j, metric in enumerate(metrics):
        ax.bar(x + (j-1.5)*width, df[metric].to_numpy(), width=width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Protocol"].tolist())
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    save_both(fig, stem)

def fig02_ec_protocols():
    p_all = locate_metric_json(["ASEEG_MTDNET_PHASE3", "official_architecture_aseeg_ec_v1"])
    p_strict = locate_metric_json(["ASEEG_MTDNET_PHASE4", "mtdnet_qc_ec_v1"])
    p_guard = locate_metric_json(["ASEEG_MTDNET_PHASE5", "mtdnet_guard_ec_v1"])
    df = pd.DataFrame([
        metric_row("All windows", read_json_file(p_all)),
        metric_row("Strict QC", read_json_file(p_strict)),
        metric_row("Boundary guard", read_json_file(p_guard)),
    ])
    df.to_csv(OUT/"Fig02_ASEEG_EC_protocols_data.csv", index=False)
    grouped_metric_plot(df, "ASEEG eyes-closed protocol comparison", "Fig02_ASEEG_EC_protocols")

# ------------------------------------------------------------
# Fig03 — ASEEG EO protocol comparison
# ------------------------------------------------------------
def fig03_eo_protocols(eo_zip):
    df = read_csv_from_zip(eo_zip, [
        "13_final_closeout/EO_T01_primary_protocols.csv",
        "06_core_analysis/protocol_metrics.csv",
    ])
    df = df[df["aggregation"].eq("mean_probability")].copy()
    plot = pd.DataFrame({
        "Protocol": df["protocol"],
        "Accuracy": 100*df["accuracy"],
        "Balanced accuracy": 100*df["balanced_accuracy"],
        "Macro-F1": 100*df["macro_f1"],
        "AUROC": 100*df["auroc"],
    })
    plot.to_csv(OUT/"Fig03_ASEEG_EO_protocols_data.csv", index=False)
    grouped_metric_plot(plot, "ASEEG eyes-open protocol comparison", "Fig03_ASEEG_EO_protocols")

# ------------------------------------------------------------
# Fig04 / Fig05 — perturbation rank-stability figures
# ------------------------------------------------------------
def fig04_ec_rank(phase14_zip):
    src = extract_png_from_zip(phase14_zip, [
        "P14_F02_rank_agreement.png",
        "report/P14_F02_rank_agreement.png",
    ])
    png_to_both(src, "Fig04_ASEEG_EC_rank_stability")

def fig05_eo_rank(eo_zip):
    src = extract_png_from_zip(eo_zip, [
        "11_channel_xai/EO_F15_channel_rank_stability.png",
        "EO_F15_channel_rank_stability.png",
    ])
    png_to_both(src, "Fig05_ASEEG_EO_rank_stability")

# ------------------------------------------------------------
# Fig06 / Fig07 — ADFTD binary best-validation ensemble
# ------------------------------------------------------------
def binary_bestval_ensemble(phase16_zip):
    parts = []
    with zipfile.ZipFile(phase16_zip) as z:
        members = [n for n in z.namelist()
                   if n.endswith("test_subject_predictions_best_subject_val.csv")]
        if len(members) != 5:
            raise RuntimeError(f"Expected 5 best-validation seed prediction files, got {len(members)}")
        for m in sorted(members):
            d = pd.read_csv(io.BytesIO(z.read(m)))
            if "p_ad" not in d.columns:
                raise KeyError(f"{m}: p_ad missing")
            parts.append(d[["subject_id", "y_true", "p_ad"]].copy())

    allp = pd.concat(parts, ignore_index=True)
    ens = allp.groupby(["subject_id", "y_true"], as_index=False)["p_ad"].mean()
    ens.to_csv(OUT/"ADFTD_binary_bestval_ensemble_subjects.csv", index=False)
    return ens

def figs06_07_binary(phase16_zip):
    ens = binary_bestval_ensemble(phase16_zip)
    y = ens["y_true"].to_numpy().astype(int)
    p = ens["p_ad"].to_numpy()

    fpr, tpr, _ = roc_curve(y, p)
    score = auc(fpr, tpr)
    fig = plt.figure(figsize=(6.2, 5.2))
    ax = fig.add_subplot(111)
    ax.plot(fpr, tpr, linewidth=2, label=f"AUROC = {score:.3f}")
    ax.plot([0,1], [0,1], linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ADFTD binary best-validation ensemble ROC")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    save_both(fig, "Fig06_ADFTD_binary_ROC")

    pred = (p >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0,1])
    fig = plt.figure(figsize=(5.5, 5.0))
    ax = fig.add_subplot(111)
    ConfusionMatrixDisplay(cm, display_labels=["HC","AD"]).plot(ax=ax, colorbar=False)
    ax.set_title("ADFTD binary best-validation ensemble confusion")
    save_both(fig, "Fig07_ADFTD_binary_confusion")

# ------------------------------------------------------------
# Fig08–Fig15 — Phase 17 final result figures
# ------------------------------------------------------------
def copy_phase17_figure(phase17_zip, suffixes, stem):
    src = extract_png_from_zip(phase17_zip, suffixes)
    png_to_both(src, stem)

def phase17_figures(phase17_zip):
    specs = [
        (["P17_ADFTD3_F03_ROC.png"], "Fig08_ADFTD3_ROC"),
        (["P17_ADFTD3_F02_confusion.png"], "Fig09_ADFTD3_confusion"),
        (["EC_SHAP_F01_channel_importance.png"], "Fig10_SHAP_ASEEG_EC"),
        (["EO_SHAP_F01_channel_importance.png"], "Fig11_SHAP_ASEEG_EO"),
        (["ADFTD_binary_SHAP_F01_channel_importance.png"], "Fig12_SHAP_ADFTD_binary"),
        (["ADFTD_threeclass_SHAP_F01_channel_heatmap.png"], "Fig13_SHAP_ADFTD_threeclass"),
        (["P17_parameters_by_dataset.png"], "Fig14_P17_parameters"),
        (["P17_FLOPs_by_dataset.png"], "Fig15_P17_FLOPs"),
    ]
    for suffixes, stem in specs:
        copy_phase17_figure(phase17_zip, suffixes, stem)

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    # Expected pipeline archives
    phase14_zip = find_zip(["Phase14_Results.zip", "Phase14_Figures.zip"])
    eo_zip = find_zip(["ASEEG_EO_FULL_RESULTS_V5.zip"])
    phase16_zip = find_zip(["Phase16_ADFTD_Results.zip"])
    phase17_zip = find_zip([
        "Phase17_FINAL_RESULTS_COMPLETE.zip",
        "Phase17_FINAL_RESULTS_COMPLETE_V2.zip",
    ])

    print("Phase14:", phase14_zip)
    print("EO:", eo_zip)
    print("Phase16:", phase16_zip)
    print("Phase17:", phase17_zip)

    fig01_workflow()
    fig02_ec_protocols()
    fig03_eo_protocols(eo_zip)
    fig04_ec_rank(phase14_zip)
    fig05_eo_rank(eo_zip)
    figs06_07_binary(phase16_zip)
    phase17_figures(phase17_zip)

    # Final validation: 15 PNG + 15 PDF.
    expected = [f"Fig{i:02d}" for i in range(1,16)]
    missing = []
    rows = []
    for prefix in expected:
        pngs = sorted(OUT.glob(prefix + "*.png"))
        pdfs = sorted(OUT.glob(prefix + "*.pdf"))
        if len(pngs) != 1 or len(pdfs) != 1:
            missing.append((prefix, len(pngs), len(pdfs)))
        else:
            rows.append({
                "figure": prefix,
                "png": pngs[0].name,
                "pdf": pdfs[0].name,
                "png_bytes": pngs[0].stat().st_size,
                "pdf_bytes": pdfs[0].stat().st_size,
            })
    if missing:
        raise RuntimeError(f"Missing or duplicate figure outputs: {missing}")

    pd.DataFrame(rows).to_csv(OUT/"PAPER_FIGURE_MANIFEST.csv", index=False)

    bundle = RESULTS/"PAPER_FIGURES_PNG_PDF.zip"
    if bundle.exists():
        bundle.unlink()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file():
                z.write(p, p.name)

    print("\nCOMPLETE")
    print("Output directory:", OUT)
    print("Bundle:", bundle)
    print("Generated:", len(list(OUT.glob("Fig*.png"))), "PNG and",
          len(list(OUT.glob("Fig*.pdf"))), "PDF files")

if __name__ == "__main__":
    main()
