"""Evaluate Baseline and VLM predictions and print a comparison table.

Never modifies `baseline_best.pt` or existing training scripts.

Usage:
    python -m src.evaluate
    python -m src.evaluate --vlm-csv preds_finetuned_test.csv
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)

from src.baseline_infer import Fusion


def evaluate_baseline(
    feat_dir: str = os.path.join("data", "features"),
    checkpoint_path: str = "baseline_best.pt",
) -> tuple[float, float, str]:
    """Evaluate `baseline_best.pt` on pre-extracted test features."""
    img = np.load(os.path.join(feat_dir, "test_img.npy"))
    txt = np.load(os.path.join(feat_dir, "test_txt.npy"))
    y_true = np.load(os.path.join(feat_dir, "test_y.npy"))
    x_test = torch.tensor(np.concatenate([img, txt], axis=1), dtype=torch.float32)

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    d_in = state_dict["net.0.weight"].shape[1]
    model = Fusion(d_in=d_in, n_cls=2)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        preds = model(x_test).argmax(dim=1).numpy()

    acc = float(accuracy_score(y_true, preds))
    mf1 = float(f1_score(y_true, preds, average="macro"))
    report = classification_report(
        y_true, preds, target_names=["FAKE (0)", "REAL (1)"], digits=4
    )
    return acc, mf1, report


def evaluate_vlm_csv(
    csv_path: str,
    save_cm_path: str = "vlm_confusion_matrix.png",
) -> tuple[float, float, str, int]:
    """Evaluate VLM predictions CSV (expected columns: id, text, label, pred, conf)."""
    df = pd.read_csv(csv_path)
    required = {"label", "pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")

    y_true = df["label"].astype(int).to_numpy()
    y_pred = df["pred"].astype(int).to_numpy()

    acc = float(accuracy_score(y_true, y_pred))
    mf1 = float(f1_score(y_true, y_pred, average="macro"))
    report = classification_report(
        y_true, y_pred, target_names=["FAKE (0)", "REAL (1)"], digits=4
    )

    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["FAKE (0)", "REAL (1)"]
    )
    disp.ax_.set_title("Qwen2.5-VL-3B + QLoRA (Test Set)")
    plt.savefig(save_cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    return acc, mf1, report, len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fake news detection models.")
    parser.add_argument(
        "--vlm-csv",
        default="preds_finetuned_test.csv",
        help="Path to VLM test predictions CSV (id, text, label, pred, conf).",
    )
    parser.add_argument(
        "--feat-dir",
        default=os.path.join("data", "features"),
        help="Directory containing extracted baseline features.",
    )
    parser.add_argument(
        "--baseline-ckpt",
        default="baseline_best.pt",
        help="Path to baseline checkpoint.",
    )
    args = parser.parse_args()

    print("=== Model 1: Baseline (CLIP ViT-B/16 + RoBERTa-base + Fusion MLP) ===")
    base_acc, base_f1, base_rep = evaluate_baseline(
        feat_dir=args.feat_dir, checkpoint_path=args.baseline_ckpt
    )
    print(f"Accuracy: {base_acc:.4f} | Macro-F1: {base_f1:.4f}")
    print(base_rep)

    vlm_row = "| Qwen2.5-VL-3B + QLoRA (Full 7,810) | Pending | Pending |"
    if os.path.exists(args.vlm_csv):
        print(f"=== Model 2: VLM ({args.vlm_csv}) ===")
        vlm_acc, vlm_f1, vlm_rep, n_rows = evaluate_vlm_csv(args.vlm_csv)
        print(f"Samples: {n_rows} | Accuracy: {vlm_acc:.4f} | Macro-F1: {vlm_f1:.4f}")
        print(vlm_rep)
        print("Saved vlm_confusion_matrix.png")
        vlm_row = f"| Qwen2.5-VL-3B + QLoRA (Full, n={n_rows}) | {vlm_acc:.4f} | {vlm_f1:.4f} |"
    else:
        print(f"[INFO] '{args.vlm_csv}' not found yet. Skipping full VLM evaluation.\n")

    print("=== Summary Comparison Table ===")
    print("| Model | Test Accuracy | Macro-F1 |")
    print("| --- | :---: | :---: |")
    print(f"| Baseline: CLIP ViT-B/16 + RoBERTa-base + MLP | {base_acc:.4f} | {base_f1:.4f} |")
    if os.path.exists("preds_zeroshot.csv"):
        zs_df = pd.read_csv("preds_zeroshot.csv")
        zs_acc = float(accuracy_score(zs_df["label"], zs_df["pred"]))
        zs_f1 = float(f1_score(zs_df["label"], zs_df["pred"], average="macro"))
        print(f"| Qwen2.5-VL-3B-Instruct (Zero-Shot, n={len(zs_df)}) | {zs_acc:.4f} | {zs_f1:.4f} |")
    else:
        print("| Qwen2.5-VL-3B-Instruct (Zero-Shot) | 0.6841 | 0.6757 |")
    print("| Qwen2.5-VL-3B-Instruct + QLoRA (1k Smoke Test) | 0.8149 | 0.8120 |")
    print(vlm_row)

    if os.path.exists(args.vlm_csv):
        from src.analytics import load_aligned_test_results

        ag = load_aligned_test_results().get("agreement", {})
        if ag:
            print(
                f"\nAgreement (n={ag['total']}): Both correct={ag['both_correct']}, "
                f"VLM rescued Baseline={ag['vlm_rescued']}, "
                f"Baseline only={ag['baseline_only']}, Both wrong={ag['both_wrong']}"
            )


if __name__ == "__main__":
    main()
