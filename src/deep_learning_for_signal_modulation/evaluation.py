"""Reusable dataset-split, evaluation metrics, latency, and plotting helpers."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .data import load_radioml
from .download import download_radioml_dataset
from .preprocessing import SplitData, load_all_splits
from .splits import SPLIT_NAMES, create_split_indices, save_splits

DEFAULT_CONFUSION_SNRS: tuple[int, ...] = (-10, 0, 10, 18)


def ensure_splits(splits_dir: str | Path, seed: int = 42) -> dict[str, SplitData]:
    """Load saved 70/15/15 splits, or download RadioML and generate them if missing."""
    root = Path(splits_dir)
    required = [root / f"{name}.npz" for name in SPLIT_NAMES]
    if not all(path.is_file() for path in required):
        print(
            f"Splits not found in {root}. Downloading RML2016.10a and generating 70/15/15 splits..."
        )
        source = download_radioml_dataset()
        dataset = load_radioml(source)
        split_indices = create_split_indices(
            dataset.modulation_labels, dataset.snr_db, seed=seed
        )
        save_splits(root, dataset, split_indices)
    return load_all_splits(root)


def filter_split_by_snr(split: SplitData, min_snr_db: int) -> SplitData:
    """Return a new SplitData keeping only samples with snr_db >= min_snr_db."""
    mask = split.snr_db >= min_snr_db
    if not mask.any():
        raise ValueError(
            f"No samples remaining in split {split.name!r} with snr_db >= {min_snr_db}"
        )
    return SplitData(
        name=split.name,
        X=split.X[mask],
        modulation_labels=split.modulation_labels[mask],
        snr_db=split.snr_db[mask],
        sample_ids=split.sample_ids[mask],
    )


def compute_classification_metrics(
    y_true: NDArray[np.integer],
    y_pred: NDArray[np.integer],
    snr_db: NDArray[np.integer],
    class_names: tuple[str, ...] | list[str],
    confusion_snrs: tuple[int, ...] = DEFAULT_CONFUSION_SNRS,
) -> dict:
    """Compute overall, per-SNR, and per-class-per-SNR classification metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    snr_db = np.asarray(snr_db, dtype=np.int64)
    labels = list(range(len(class_names)))

    overall = {
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }

    cls_report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    cls_report_df = pd.DataFrame(cls_report_dict).T

    snrs = sorted(np.unique(snr_db).tolist())
    per_snr_rows: list[dict] = []
    per_class_snr_rows: list[dict] = []

    for snr in snrs:
        mask = snr_db == snr
        yt = y_true[mask]
        yp = y_pred[mask]
        per_snr_rows.append(
            {
                "snr_db": int(snr),
                "support": int(mask.sum()),
                "accuracy": float(accuracy_score(yt, yp)),
                "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
                "macro_precision": float(
                    precision_score(yt, yp, average="macro", zero_division=0)
                ),
                "macro_recall": float(
                    recall_score(yt, yp, average="macro", zero_division=0)
                ),
            }
        )
        for idx, cls_name in enumerate(class_names):
            cls_mask = yt == idx
            cls_acc = float((yp[cls_mask] == idx).mean()) if cls_mask.any() else 0.0
            per_class_snr_rows.append(
                {
                    "snr_db": int(snr),
                    "modulation": str(cls_name),
                    "support": int(cls_mask.sum()),
                    "accuracy": cls_acc,
                }
            )

    cm_overall = confusion_matrix(y_true, y_pred, labels=labels)
    cm_by_snr = {}
    for snr in confusion_snrs:
        mask = snr_db == snr
        if mask.any():
            cm_by_snr[int(snr)] = confusion_matrix(
                y_true[mask], y_pred[mask], labels=labels
            )

    return {
        "overall": overall,
        "classification_report_df": cls_report_df,
        "per_snr_df": pd.DataFrame(per_snr_rows),
        "per_class_snr_df": pd.DataFrame(per_class_snr_rows),
        "confusion_matrix_overall": cm_overall,
        "confusion_matrices_by_snr": cm_by_snr,
    }


def benchmark_inference_latency(
    model: nn.Module,
    sample_batch: torch.Tensor | NDArray[np.float32],
    device: torch.device,
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> dict:
    """Measure model parameter count and inference latency on the target device."""
    model_eval = copy.deepcopy(model).to(device).eval()
    tensor_x = (
        torch.from_numpy(np.ascontiguousarray(sample_batch, dtype=np.float32))
        if isinstance(sample_batch, np.ndarray)
        else sample_batch.float()
    ).to(device)
    n_samples = int(tensor_x.size(0))

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model_eval(tensor_x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed_runs):
            _ = model_eval(tensor_x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    ms_per_batch = (elapsed / timed_runs) * 1e3
    us_per_sample = (elapsed / (timed_runs * n_samples)) * 1e6
    samples_per_sec = (timed_runs * n_samples) / elapsed
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "device": str(device),
        "batch_size": n_samples,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "ms_per_batch": round(ms_per_batch, 4),
        "us_per_sample": round(us_per_sample, 4),
        "throughput_samples_per_sec": round(samples_per_sec, 1),
    }


def plot_training_curves(
    history: dict,
    title_prefix: str = "Model",
) -> None:
    """Plot training/validation loss and accuracy curves from `model.fit()` history."""
    train_loss = history["train_loss"]
    val_loss = history.get("val_loss", [])
    train_acc = history.get("train_acc", [])
    val_acc = history.get("val_acc", [])
    epochs = np.arange(1, len(train_loss) + 1)
    best_epoch = history.get("best_epoch")

    has_acc = bool(train_acc)
    ncols = 2 if has_acc else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.5))
    ax_loss = axes[0] if has_acc else axes

    ax_loss.plot(epochs, train_loss, marker="o", markersize=3.5, label="Train Loss")
    if val_loss:
        ax_loss.plot(epochs, val_loss, marker="s", markersize=3.5, label="Validation Loss")
    if best_epoch:
        ax_loss.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Epoch ({best_epoch})",
        )
    ax_loss.set_title(f"{title_prefix} — Loss vs. Epoch")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle=":", alpha=0.6)
    ax_loss.legend()

    if has_acc:
        ax_acc = axes[1]
        ax_acc.plot(
            epochs,
            np.asarray(train_acc) * 100.0,
            marker="o",
            markersize=3.5,
            label="Train Acc (%)",
        )
        if val_acc:
            ax_acc.plot(
                epochs,
                np.asarray(val_acc) * 100.0,
                marker="s",
                markersize=3.5,
                label="Validation Acc (%)",
            )
        if best_epoch:
            ax_acc.axvline(
                best_epoch,
                color="gray",
                linestyle="--",
                linewidth=1.2,
                label=f"Best Epoch ({best_epoch})",
            )
        ax_acc.set_title(f"{title_prefix} — Accuracy vs. Epoch")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, linestyle=":", alpha=0.6)
        ax_acc.legend()

    plt.tight_layout()
    plt.show()


def plot_prediction_heatmap(
    y_true: NDArray[np.integer] | None = None,
    y_pred: NDArray[np.integer] | None = None,
    class_names: tuple[str, ...] | list[str] = (),
    cm: NDArray[np.integer] | None = None,
    normalize: bool = True,
    title: str = "Prediction Confusion Heatmap",
) -> None:
    """Plot a confusion matrix heatmap from (y_true, y_pred) or a precomputed matrix."""
    if cm is None:
        if y_true is None or y_pred is None:
            raise ValueError("Provide either `cm` or both `y_true` and `y_pred`.")
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display_cm = np.divide(cm.astype(np.float64), row_sums, where=row_sums > 0)
        fmt = ".2f"
    else:
        display_cm = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(display_cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    thresh = display_cm.max() / 2.0 if display_cm.size else 0.0
    for i in range(display_cm.shape[0]):
        for j in range(display_cm.shape[1]):
            val = display_cm[i, j]
            color = "white" if val > thresh else "black"
            ax.text(
                j, i, format(val, fmt),
                ha="center", va="center", color=color, fontsize=8,
            )

    plt.tight_layout()
    plt.show()


def plot_accuracy_and_f1_vs_snr(
    per_snr_df: pd.DataFrame,
    title: str = "Accuracy & Macro-F1 vs. SNR",
) -> None:
    """Plot overall accuracy (%) and macro-F1 (%) across SNR levels."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(
        per_snr_df["snr_db"],
        per_snr_df["accuracy"] * 100.0,
        marker="o",
        linewidth=2.0,
        label="Accuracy (%)",
    )
    ax.plot(
        per_snr_df["snr_db"],
        per_snr_df["macro_f1"] * 100.0,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        label="Macro-F1 (%)",
    )
    ax.set_title(title)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(per_snr_df["snr_db"].tolist())
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_per_class_accuracy_vs_snr(
    per_class_snr_df: pd.DataFrame,
    class_names: tuple[str, ...] | list[str],
    title: str = "Per-Class Accuracy vs. SNR",
) -> None:
    """Plot accuracy vs. SNR for each modulation class."""
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for cls_name in class_names:
        sub = per_class_snr_df[per_class_snr_df["modulation"] == cls_name].sort_values(
            "snr_db"
        )
        ax.plot(
            sub["snr_db"],
            sub["accuracy"] * 100.0,
            marker="o",
            markersize=3.5,
            linewidth=1.5,
            label=cls_name,
        )
    snrs = sorted(per_class_snr_df["snr_db"].unique().tolist())
    ax.set_title(title)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(snrs)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrices_by_snr(
    confusion_matrices_by_snr: dict[int, NDArray[np.integer]],
    class_names: tuple[str, ...] | list[str],
    normalize: bool = True,
) -> None:
    """Plot a grid of confusion matrix heatmaps for selected SNR levels."""
    snrs = sorted(confusion_matrices_by_snr.keys())
    if not snrs:
        return
    ncols = 2
    nrows = int(np.ceil(len(snrs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5.5 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    ticks = np.arange(len(class_names))

    for ax, snr in zip(axes_flat, snrs):
        cm = np.asarray(confusion_matrices_by_snr[snr])
        if normalize:
            row_sums = cm.sum(axis=1, keepdims=True)
            disp = np.divide(cm.astype(np.float64), row_sums, where=row_sums > 0)
            fmt = ".2f"
        else:
            disp = cm
            fmt = "d"
        ax.imshow(disp, interpolation="nearest", cmap="Blues")
        ax.set_title(f"SNR = {snr:+d} dB")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        thresh = disp.max() / 2.0 if disp.size else 0.0
        for i in range(disp.shape[0]):
            for j in range(disp.shape[1]):
                val = disp[i, j]
                ax.text(
                    j, i, format(val, fmt),
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=7,
                )

    for ax in axes_flat[len(snrs):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def plot_multi_model_loss_curves(results: list[dict]) -> None:
    """Plot train/validation loss curves for multiple experiments in a grid."""
    n = len(results)
    if n == 0:
        return
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows), sharex=False)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, res in zip(axes_flat, results):
        hist = res["history"]
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], label="Train Loss", color="#2563eb", linewidth=1.8)
        if hist.get("val_loss"):
            ax.plot(epochs, hist["val_loss"], label="Val Loss", color="#ea580c", linewidth=1.8)
        if hist.get("best_epoch"):
            ax.axvline(
                hist["best_epoch"],
                color="#0f766e",
                linestyle="--",
                linewidth=1.2,
                label=f"Best ({hist['best_epoch']})",
            )
        ax.set_title(res["name"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, frameon=True)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Training & Validation Loss Curves Across All Models", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()


def plot_multi_model_snr_curves(results: list[dict]) -> None:
    """Overlay Test Accuracy (%) and Macro-F1 (%) vs. SNR for all models."""
    if not results:
        return
    palette = ["#1d4ed8", "#60a5fa", "#059669", "#34d399", "#d97706", "#fbbf24", "#7c3aed", "#c084fc"]
    markers = ["o", "o", "s", "s", "^", "^", "D", "D"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)
    for idx, res in enumerate(results):
        snr_df = res["metrics"]["per_snr_df"]
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        linestyle = "--" if res.get("min_snr_db") is not None else "-"
        label = res["name"]

        axes[0].plot(
            snr_df["snr_db"],
            snr_df["accuracy"] * 100.0,
            color=color,
            marker=marker,
            markersize=4,
            linestyle=linestyle,
            linewidth=1.9,
            label=label,
        )
        axes[1].plot(
            snr_df["snr_db"],
            snr_df["macro_f1"] * 100.0,
            color=color,
            marker=marker,
            markersize=4,
            linestyle=linestyle,
            linewidth=1.9,
            label=label,
        )

    snrs = sorted(results[0]["metrics"]["per_snr_df"]["snr_db"].unique().tolist())
    for ax, title, ylabel in [
        (axes[0], "Test Accuracy vs. SNR", "Accuracy (%)"),
        (axes[1], "Test Macro-F1 vs. SNR", "Macro-F1 (%)"),
    ]:
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(snrs)
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("Model Performance Across SNR Levels (Solid = All SNRs, Dashed = SNR >= k)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def plot_multi_model_summary_bars(comparison_df: pd.DataFrame) -> None:
    """Grouped horizontal/vertical bar chart comparing key test metrics across models."""
    if comparison_df.empty:
        return
    metrics_cols = [
        ("test_acc_%", "Overall Acc (%)", "#2563eb"),
        ("high_snr_acc_% (>=0dB)", "High-SNR Acc (>=0 dB)", "#059669"),
        ("low_snr_acc_% (<0dB)", "Low-SNR Acc (<0 dB)", "#d97706"),
    ]
    x = np.arange(len(comparison_df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    for offset_idx, (col, label, color) in enumerate(metrics_cols):
        vals = comparison_df[col].to_numpy(dtype=float)
        bars = ax.bar(x + (offset_idx - 1) * width, vals, width=width, label=label, color=color, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_title("Overall, High-SNR, and Low-SNR Test Accuracy Comparison", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["experiment"], rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.show()


def plot_multi_model_class_heatmap(
    results: list[dict],
    class_names: tuple[str, ...] | list[str],
) -> None:
    """Plot a Models x Modulation-Classes heatmap of per-class test F1-score."""
    if not results:
        return
    matrix = np.zeros((len(results), len(class_names)), dtype=np.float64)
    model_names = []
    for i, res in enumerate(results):
        model_names.append(res["name"])
        rep = res["metrics"]["classification_report_df"]
        for j, cls_name in enumerate(class_names):
            matrix[i, j] = float(rep.loc[str(cls_name), "f1-score"]) * 100.0

    fig, ax = plt.subplots(figsize=(12, 1.0 + 0.7 * len(results)))
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("F1-Score (%)")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=9)
    ax.set_title("Per-Class Test F1-Score (%) Across All Models", fontsize=12.5, fontweight="bold")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            ax.text(
                j, i, f"{val:.1f}",
                ha="center", va="center",
                color="white" if val > 55 else "black",
                fontsize=8,
            )

    plt.tight_layout()
    plt.show()


def plot_multi_model_confusion_grid(
    results: list[dict],
    class_names: tuple[str, ...] | list[str],
    normalize: bool = True,
) -> None:
    """Plot overall test confusion matrices for all models in a 2-column grid."""
    n = len(results)
    if n == 0:
        return
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 6.0 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    ticks = np.arange(len(class_names))

    for ax, res in zip(axes_flat, results):
        cm = np.asarray(res["metrics"]["confusion_matrix_overall"])
        if normalize:
            row_sums = cm.sum(axis=1, keepdims=True)
            disp = np.divide(cm.astype(np.float64), row_sums, where=row_sums > 0)
            fmt = ".2f"
        else:
            disp = cm
            fmt = "d"
        ax.imshow(disp, interpolation="nearest", cmap="Blues")
        acc_pct = res["metrics"]["overall"]["accuracy"] * 100.0
        ax.set_title(f"{res['name']} (Acc: {acc_pct:.2f}%)", fontsize=10.5, fontweight="bold")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        thresh = disp.max() / 2.0 if disp.size else 0.0
        for i in range(disp.shape[0]):
            for j in range(disp.shape[1]):
                val = disp[i, j]
                ax.text(
                    j, i, format(val, fmt),
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=7,
                )

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Overall Test Confusion Matrices Across All Models", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()

