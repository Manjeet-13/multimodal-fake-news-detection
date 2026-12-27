"""Offline comparison & analytics across Baseline and Kaggle VLM test predictions.

Combines:
- Model 1: Local Baseline (`baseline_best.pt` on `data/features/test_*.npy`)
- Model 2a: Qwen2.5-VL-3B Zero-Shot (`preds_zeroshot.csv`)
- Model 2b: Qwen2.5-VL-3B + QLoRA 1k Smoke Test (reported metric)
- Model 2c: Qwen2.5-VL-3B + QLoRA Full 7.8k (`preds_finetuned_test.csv`)
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from src.baseline_infer import Fusion

TEST_CSV_PATH = os.path.join("data", "processed", "test.csv")
FEAT_DIR = os.path.join("data", "features")
BASELINE_CKPT = "baseline_best.pt"
ZEROSHOT_CSV = "preds_zeroshot.csv"
FINETUNED_CSV = "preds_finetuned_test.csv"

# Smoke-test benchmark reported by user from Kaggle 1k QLoRA run
SMOKE_TEST_METRICS = {
    "name": "Qwen2.5-VL-3B + QLoRA (1k Smoke Test)",
    "accuracy": 0.8149,
    "macro_f1": 0.8120,
    "notes": "Kaggle T4, 1,000 train samples, 1 epoch",
}


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    mf1 = float(f1_score(y_true, y_pred, average="macro"))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": acc,
        "macro_f1": mf1,
        "fake_prec": float(prec[0]),
        "fake_rec": float(rec[0]),
        "fake_f1": float(f1[0]),
        "real_prec": float(prec[1]),
        "real_rec": float(rec[1]),
        "real_f1": float(f1[1]),
    }


@lru_cache(maxsize=1)
def load_aligned_test_results() -> dict[str, Any]:
    """Load test labels and aligned predictions for Baseline, Zero-Shot VLM, and QLoRA VLM."""
    test_df = pd.read_csv(TEST_CSV_PATH)[["id", "text", "label"]].copy()
    test_df["id"] = test_df["id"].astype(str)
    test_df["label"] = test_df["label"].astype(int)

    # Evaluate Baseline MLP directly on pre-extracted test features (fast, deterministic)
    img = np.load(os.path.join(FEAT_DIR, "test_img.npy"))
    txt = np.load(os.path.join(FEAT_DIR, "test_txt.npy"))
    x_test = torch.tensor(np.concatenate([img, txt], axis=1), dtype=torch.float32)

    state_dict = torch.load(BASELINE_CKPT, map_location="cpu", weights_only=True)
    d_in = state_dict["net.0.weight"].shape[1]
    model = Fusion(d_in=d_in, n_cls=2)
    model.load_state_dict(state_dict)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x_test), dim=1).numpy()
    base_pred = probs.argmax(axis=1)
    base_conf = probs.max(axis=1)

    test_df["base_pred"] = base_pred.astype(int)
    test_df["base_conf"] = base_conf.astype(float)

    has_zs = os.path.exists(ZEROSHOT_CSV)
    has_ft = os.path.exists(FINETUNED_CSV)

    if has_zs:
        zs_df = pd.read_csv(ZEROSHOT_CSV)[["id", "pred", "conf"]].rename(
            columns={"pred": "zs_pred", "conf": "zs_conf"}
        )
        zs_df["id"] = zs_df["id"].astype(str)
        test_df = test_df.merge(zs_df, on="id", how="left")

    if has_ft:
        ft_df = pd.read_csv(FINETUNED_CSV)[["id", "pred", "conf"]].rename(
            columns={"pred": "ft_pred", "conf": "ft_conf"}
        )
        ft_df["id"] = ft_df["id"].astype(str)
        test_df = test_df.merge(ft_df, on="id", how="left")

    y_true = test_df["label"].to_numpy()
    metrics: dict[str, dict[str, float]] = {
        "baseline": _compute_metrics(y_true, test_df["base_pred"].to_numpy()),
    }
    if has_zs:
        metrics["zeroshot"] = _compute_metrics(y_true, test_df["zs_pred"].astype(int).to_numpy())
    if has_ft:
        metrics["finetuned"] = _compute_metrics(y_true, test_df["ft_pred"].astype(int).to_numpy())

    agreement: dict[str, int] = {}
    if has_ft:
        base_ok = test_df["base_pred"] == test_df["label"]
        ft_ok = test_df["ft_pred"] == test_df["label"]
        agreement = {
            "total": int(len(test_df)),
            "both_correct": int((base_ok & ft_ok).sum()),
            "vlm_rescued": int((~base_ok & ft_ok).sum()),
            "baseline_only": int((base_ok & ~ft_ok).sum()),
            "both_wrong": int((~base_ok & ~ft_ok).sum()),
        }

    return {
        "df": test_df,
        "metrics": metrics,
        "agreement": agreement,
        "has_zeroshot": has_zs,
        "has_finetuned": has_ft,
    }


def build_benchmark_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary_df, per_class_df) for display in Gradio."""
    data = load_aligned_test_results()
    m = data["metrics"]

    summary_rows = [
        {
            "Model": "CLIP ViT-B/16 + RoBERTa-base + MLP (Local Baseline)",
            "Training Data": "7,810 (Local RTX 3050)",
            "Test Accuracy": f"{m['baseline']['accuracy']:.4f}",
            "Macro-F1": f"{m['baseline']['macro_f1']:.4f}",
            "Runtime": "Local (4 GB VRAM / CPU)",
        }
    ]
    if "zeroshot" in m:
        summary_rows.append(
            {
                "Model": "Qwen2.5-VL-3B-Instruct (Zero-Shot)",
                "Training Data": "None (Zero-Shot)",
                "Test Accuracy": f"{m['zeroshot']['accuracy']:.4f}",
                "Macro-F1": f"{m['zeroshot']['macro_f1']:.4f}",
                "Runtime": "Kaggle T4 GPU (preds_zeroshot.csv)",
            }
        )
    summary_rows.append(
        {
            "Model": SMOKE_TEST_METRICS["name"],
            "Training Data": "1,000 (1 epoch QLoRA)",
            "Test Accuracy": f"{SMOKE_TEST_METRICS['accuracy']:.4f}",
            "Macro-F1": f"{SMOKE_TEST_METRICS['macro_f1']:.4f}",
            "Runtime": "Kaggle T4 GPU",
        }
    )
    if "finetuned" in m:
        summary_rows.append(
            {
                "Model": "Qwen2.5-VL-3B-Instruct + QLoRA (Full Fine-Tune)",
                "Training Data": "7,810 (1 epoch NF4 r=16)",
                "Test Accuracy": f"{m['finetuned']['accuracy']:.4f}",
                "Macro-F1": f"{m['finetuned']['macro_f1']:.4f}",
                "Runtime": "Kaggle T4 GPU (preds_finetuned_test.csv)",
            }
        )

    per_class_rows = []
    label_map = [
        ("baseline", "Model 1: CLIP + RoBERTa Baseline"),
        ("zeroshot", "Model 2a: Qwen2.5-VL-3B Zero-Shot"),
        ("finetuned", "Model 2b: Qwen2.5-VL-3B QLoRA (Full)"),
    ]
    for key, title in label_map:
        if key not in m:
            continue
        row = m[key]
        per_class_rows.append(
            {
                "Model": title,
                "FAKE Precision": round(row["fake_prec"], 4),
                "FAKE Recall": round(row["fake_rec"], 4),
                "FAKE F1": round(row["fake_f1"], 4),
                "REAL Precision": round(row["real_prec"], 4),
                "REAL Recall": round(row["real_rec"], 4),
                "REAL F1": round(row["real_f1"], 4),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(per_class_rows)


def generate_comparison_chart() -> plt.Figure:
    """Create a 2-panel chart comparing overall Accuracy/Macro-F1 and per-class F1."""
    data = load_aligned_test_results()
    m = data["metrics"]

    models = ["Baseline\n(CLIP+RoBERTa)", "Qwen2.5-VL\nZero-Shot", "Qwen2.5-VL\nQLoRA (1k)", "Qwen2.5-VL\nQLoRA (7.8k)"]
    accs = [
        m["baseline"]["accuracy"] * 100,
        (m["zeroshot"]["accuracy"] if "zeroshot" in m else 0.6841) * 100,
        SMOKE_TEST_METRICS["accuracy"] * 100,
        (m["finetuned"]["accuracy"] if "finetuned" in m else 0.0) * 100,
    ]
    f1s = [
        m["baseline"]["macro_f1"] * 100,
        (m["zeroshot"]["macro_f1"] if "zeroshot" in m else 0.6757) * 100,
        SMOKE_TEST_METRICS["macro_f1"] * 100,
        (m["finetuned"]["macro_f1"] if "finetuned" in m else 0.0) * 100,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=130)
    x = np.arange(len(models))
    w = 0.35

    b1 = ax1.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#2563eb")
    b2 = ax1.bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color="#10b981")
    ax1.set_ylim(55, 96)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Overall Test Performance (n = 994)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    # Panel 2: Per-class F1
    pc_names = ["Baseline"]
    fake_f1s = [m["baseline"]["fake_f1"] * 100]
    real_f1s = [m["baseline"]["real_f1"] * 100]
    if "zeroshot" in m:
        pc_names.append("VLM Zero-Shot")
        fake_f1s.append(m["zeroshot"]["fake_f1"] * 100)
        real_f1s.append(m["zeroshot"]["real_f1"] * 100)
    if "finetuned" in m:
        pc_names.append("VLM QLoRA (Full)")
        fake_f1s.append(m["finetuned"]["fake_f1"] * 100)
        real_f1s.append(m["finetuned"]["real_f1"] * 100)

    x2 = np.arange(len(pc_names))
    b3 = ax2.bar(x2 - w / 2, fake_f1s, w, label="FAKE (0) F1", color="#ef4444")
    b4 = ax2.bar(x2 + w / 2, real_f1s, w, label="REAL (1) F1", color="#22c55e")
    ax2.set_ylim(55, 96)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(pc_names, fontsize=9.5)
    ax2.set_ylabel("F1 Score (%)")
    ax2.set_title("Per-Class F1 Comparison (FAKE vs REAL)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.6,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def generate_confusion_matrices_figure() -> plt.Figure:
    """Plot side-by-side confusion matrices for Baseline, Zero-Shot VLM, and Fine-Tuned VLM."""
    data = load_aligned_test_results()
    df = data["df"]
    y_true = df["label"].to_numpy()

    panels = [("Baseline (CLIP+RoBERTa)", df["base_pred"].to_numpy(), "Blues")]
    if data["has_zeroshot"]:
        panels.append(("Qwen2.5-VL Zero-Shot", df["zs_pred"].astype(int).to_numpy(), "Oranges"))
    if data["has_finetuned"]:
        panels.append(("Qwen2.5-VL QLoRA (Full)", df["ft_pred"].astype(int).to_numpy(), "Greens"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.0), dpi=130)
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, y_pred, cmap) in zip(axes, panels):
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            display_labels=["FAKE", "REAL"],
            cmap=cmap,
            colorbar=False,
            ax=ax,
        )
        acc = accuracy_score(y_true, y_pred) * 100
        ax.set_title(f"{title}\nAcc: {acc:.2f}%", fontsize=10, fontweight="bold")

    fig.tight_layout()
    return fig


def generate_confidence_figure() -> plt.Figure:
    """Compare prediction confidence distributions across models."""
    data = load_aligned_test_results()
    df = data["df"]

    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=130)
    bins = np.linspace(0.5, 1.0, 21)
    ax.hist(
        df["base_conf"],
        bins=bins,
        alpha=0.45,
        label="Baseline (CLIP+RoBERTa)",
        color="#2563eb",
        edgecolor="white",
    )
    if data["has_zeroshot"]:
        ax.hist(
            df["zs_conf"],
            bins=bins,
            alpha=0.45,
            label="Qwen2.5-VL Zero-Shot",
            color="#f59e0b",
            edgecolor="white",
        )
    if data["has_finetuned"]:
        ax.hist(
            df["ft_conf"],
            bins=bins,
            alpha=0.55,
            label="Qwen2.5-VL QLoRA (Full)",
            color="#10b981",
            edgecolor="white",
        )

    ax.set_xlabel("Model Confidence on Predicted Class")
    ax.set_ylabel("Number of Test Posts")
    ax.set_title("Confidence Calibration Across 994 Test Samples")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    return fig
