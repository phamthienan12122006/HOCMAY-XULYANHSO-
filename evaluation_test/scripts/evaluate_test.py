#!/usr/bin/env python3
"""Evaluate the locked best ML model (chosen strictly on Validation) on the Test set.

Strict anti-leakage guarantees:
- Loads the locked model bundle `models/best_model.joblib` without retraining or tuning.
- Joins Test metadata (`split.csv`, `manifest.csv`, `roi.csv`) and features strictly
  by `image_id` (1-to-1 merge, never by row order).
- Verifies zero `patient_id` overlap between Train+Validation and Test.
- Verifies 100% prediction parity with `results/test_predictions.csv` and `argmax(predict_proba)`.

Outputs:
- evaluation_test/results/test_metrics.csv
- evaluation_test/results/per_class_metrics.csv
- evaluation_test/results/test_predictions_detailed.csv
- evaluation_test/figures/per_class_performance.png
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RANDOM_SEED = 42
KL_CLASSES = [0, 1, 2, 3, 4]
KL_CLINICAL = {
    0: "Normal",
    1: "Doubtful",
    2: "Minimal",
    3: "Moderate",
    4: "Severe",
}


def plot_per_class_performance(per_class_df: pd.DataFrame, out_path: Path) -> None:
    """Create a 2-panel academic figure: per-class Precision/Recall/F1 + Error direction."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    x = np.arange(len(KL_CLASSES))
    width = 0.25
    metrics = [
        ("precision", "Precision", "#2563EB"),
        ("recall", "Recall", "#059669"),
        ("f1_score", "F1-score", "#D97706"),
    ]
    for i, (col, label, color) in enumerate(metrics):
        vals = per_class_df[col].to_numpy()
        bars = ax1.bar(
            x + (i - 1) * width,
            vals,
            width=width * 0.9,
            label=label,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#111827",
            )

    supports = per_class_df["support"].to_numpy()
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"KL-{c}\n({KL_CLINICAL[c]})\nn={n}" for c, n in zip(KL_CLASSES, supports)],
        fontsize=9.2,
    )
    ax1.set_ylim(0, 0.92)
    ax1.set_ylabel("Giá trị chỉ số", fontsize=10.5)
    ax1.set_title(
        "(a) Precision, Recall và F1-score theo từng lớp KL",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(frameon=True, loc="upper right")
    ax1.grid(axis="x", visible=False)

    # Panel (b): Stacked breakdown of Correct / Under-predicted / Over-predicted (%)
    correct_pct = (per_class_df["correct"] / per_class_df["support"] * 100.0).to_numpy()
    under_pct = (
        per_class_df["under_pred_count"] / per_class_df["support"] * 100.0
    ).to_numpy()
    over_pct = (
        per_class_df["over_pred_count"] / per_class_df["support"] * 100.0
    ).to_numpy()

    b1 = ax2.bar(
        x,
        correct_pct,
        width=0.58,
        label="Dự đoán đúng",
        color="#10B981",
        edgecolor="#1F2937",
        linewidth=0.6,
    )
    b2 = ax2.bar(
        x,
        under_pct,
        width=0.58,
        bottom=correct_pct,
        label="Dự đoán thấp hơn (y_pred < y_true)",
        color="#EF4444",
        edgecolor="#1F2937",
        linewidth=0.6,
    )
    b3 = ax2.bar(
        x,
        over_pct,
        width=0.58,
        bottom=correct_pct + under_pct,
        label="Dự đoán cao hơn (y_pred > y_true)",
        color="#3B82F6",
        edgecolor="#1F2937",
        linewidth=0.6,
    )

    for i in range(len(x)):
        if correct_pct[i] >= 10:
            ax2.text(
                x[i],
                correct_pct[i] / 2.0,
                f"{correct_pct[i]:.1f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="white",
            )
        if under_pct[i] >= 10:
            ax2.text(
                x[i],
                correct_pct[i] + under_pct[i] / 2.0,
                f"{under_pct[i]:.1f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="white",
            )
        if over_pct[i] >= 10:
            ax2.text(
                x[i],
                correct_pct[i] + under_pct[i] + over_pct[i] / 2.0,
                f"{over_pct[i]:.1f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="white",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"KL-{c}" for c in KL_CLASSES], fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 130)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Tỷ lệ trên lớp thực tế (%)", fontsize=10.5)
    ax2.set_title(
        "(b) Tỷ lệ đúng và hướng lệch theo từng lớp KL",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(frameon=True, loc="upper center", fontsize=8.4, ncol=1)
    ax2.grid(axis="x", visible=False)

    fig.suptitle(
        "Hiệu suất phân loại theo từng lớp KL trên tập Test (n = 1,656) — Nhánh A | Logistic Regression",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate locked best model on Test set without retraining"
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--eval-dir", type=Path, default=Path("evaluation_test"))
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    eval_dir = (
        args.eval_dir if args.eval_dir.is_absolute() else (repo / args.eval_dir)
    )
    res_dir = eval_dir / "results"
    fig_dir = eval_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load locked model & verify Validation selection record
    model_path = repo / "models" / "best_model.joblib"
    val_results_path = repo / "results" / "validation_results.csv"
    prev_test_pred_path = repo / "results" / "test_predictions.csv"

    bundle = joblib.load(model_path)
    val_df = pd.read_csv(val_results_path)
    val_winner = val_df.sort_values(
        ["macro_f1", "qwk", "mae_kl", "accuracy"],
        ascending=[False, False, True, False],
    ).iloc[0]

    branch = str(bundle["branch"])
    model_name = str(bundle["model_name"])
    assert branch == str(val_winner["branch"]) and model_name == str(
        val_winner["model"]
    ), "Locked model bundle does not match Validation winner!"

    feature_cols: List[str] = list(bundle["feature_info"]["feature_columns"])
    feat_path = repo / "features" / f"features_{branch}.csv"

    # 2. Load metadata, ROI coordinates, and features with strict 1-to-1 image_id merges
    manifest = pd.read_csv(
        repo / "data" / "metadata" / "manifest.csv",
        dtype={"image_id": str, "patient_id": str},
    )
    split_df = pd.read_csv(
        repo / "data" / "metadata" / "split.csv",
        dtype={"image_id": str, "patient_id": str},
    )
    roi_df = pd.read_csv(repo / "roi.csv")
    roi_df["image_id"] = roi_df["file"].str.replace(".png", "", regex=False)
    feat_df = pd.read_csv(feat_path, dtype={"image_id": str, "patient_id": str})

    # Verify zero patient_id leakage between Train+Val and Test
    non_test_patients = set(
        split_df.loc[split_df["split"].isin(["train", "validation"]), "patient_id"]
    )
    test_split = split_df.loc[split_df["split"] == "test"].copy()
    test_patients = set(test_split["patient_id"])
    assert len(non_test_patients & test_patients) == 0, "Patient leakage detected!"
    assert test_split["image_id"].is_unique and len(test_split) == 1656

    test_df = (
        test_split[["image_id", "patient_id", "kl_grade", "split"]]
        .merge(
            manifest[
                ["image_id", "patient_id", "kl_grade", "file_name", "relative_path", "knee_side"]
            ],
            on=["image_id", "patient_id", "kl_grade"],
            how="inner",
            validate="one_to_one",
        )
        .merge(
            roi_df[["image_id", "x", "y", "w", "h", "phuong_phap"]],
            on="image_id",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            feat_df[["image_id"] + feature_cols],
            on="image_id",
            how="inner",
            validate="one_to_one",
        )
    )
    assert len(test_df) == 1656, f"Expected 1,656 Test rows, got {len(test_df)}"
    assert all((repo / p).is_file() for p in test_df["relative_path"]), (
        "Missing raw image file in Test split!"
    )

    # 3. Run inference using locked model & verify parity with existing test_predictions.csv
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    assert np.isfinite(X_test).all(), "Non-finite feature value found in X_test!"
    y_true = test_df["kl_grade"].to_numpy(dtype=int)
    y_pred = bundle["estimator"].predict(X_test)
    proba = bundle["estimator"].predict_proba(X_test)
    assert proba.shape == (len(test_df), 5)
    assert np.array_equal(np.argmax(proba, axis=1), y_pred), (
        "argmax(predict_proba) != predict()"
    )

    if prev_test_pred_path.is_file():
        prev_df = pd.read_csv(prev_test_pred_path, dtype={"image_id": str})
        chk = (
            test_df[["image_id"]]
            .assign(y_true_live=y_true, y_pred_live=y_pred)
            .merge(prev_df, on="image_id", how="inner", validate="one_to_one")
        )
        assert len(chk) == 1656
        assert (chk["y_true_live"] == chk["y_true"]).all()
        assert (chk["y_pred_live"] == chk["y_pred"]).all()

    # 4. Compute objective image quality stats on all 1,656 Test images
    means, stds, laps = [], [], []
    for rel_p in test_df["relative_path"]:
        im = cv2.imread(str(repo / rel_p), cv2.IMREAD_GRAYSCALE)
        assert im is not None, f"Failed to read {rel_p}"
        means.append(float(im.mean()))
        stds.append(float(im.std()))
        laps.append(float(cv2.Laplacian(im, cv2.CV_64F).var()))

    signed_err = y_pred - y_true
    abs_err = np.abs(signed_err)
    is_correct = y_pred == y_true

    detailed_df = pd.DataFrame(
        {
            "image_id": test_df["image_id"].to_numpy(),
            "patient_id": test_df["patient_id"].to_numpy(),
            "knee_side": test_df["knee_side"].to_numpy(),
            "file_name": test_df["file_name"].to_numpy(),
            "image_path": test_df["relative_path"].to_numpy(),
            "branch": branch,
            "model": model_name,
            "true_label": y_true,
            "pred_label": y_pred,
            "signed_error": signed_err,
            "absolute_error": abs_err,
            "is_correct": is_correct,
            "prob_KL0": np.round(proba[:, 0], 6),
            "prob_KL1": np.round(proba[:, 1], 6),
            "prob_KL2": np.round(proba[:, 2], 6),
            "prob_KL3": np.round(proba[:, 3], 6),
            "prob_KL4": np.round(proba[:, 4], 6),
            "pred_confidence": np.round(proba.max(axis=1), 6),
            "true_class_prob": np.round(proba[np.arange(len(y_true)), y_true], 6),
            "mean_intensity": np.round(means, 3),
            "std_intensity": np.round(stds, 3),
            "laplacian_var": np.round(laps, 3),
            "roi_x": test_df["x"].to_numpy(dtype=int),
            "roi_y": test_df["y"].to_numpy(dtype=int),
            "roi_w": test_df["w"].to_numpy(dtype=int),
            "roi_h": test_df["h"].to_numpy(dtype=int),
            "roi_method": test_df["phuong_phap"].to_numpy(),
        }
    )
    detailed_df.to_csv(res_dir / "test_predictions_detailed.csv", index=False)

    # 5. Compute & save test_metrics.csv
    tz_vn = timezone(timedelta(hours=7))
    acc = float(accuracy_score(y_true, y_pred))
    m_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    m_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    m_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    w_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    mae = float(mean_absolute_error(y_true, y_pred))
    within_1 = float((abs_err <= 1).mean())
    n_correct = int(is_correct.sum())
    n_mis = int((~is_correct).sum())
    n_under = int((signed_err < 0).sum())
    n_over = int((signed_err > 0).sum())
    mean_signed = float(signed_err.mean())

    metrics_df = pd.DataFrame(
        [
            {
                "branch": branch,
                "branch_description": str(bundle["branch_description"]),
                "model": model_name,
                "best_params": json.dumps(bundle["best_params"], sort_keys=True),
                "n_test_samples": int(len(y_true)),
                "n_test_patients": int(len(test_patients)),
                "n_correct": n_correct,
                "n_misclassified": n_mis,
                "accuracy": round(acc, 6),
                "macro_precision": round(m_prec, 6),
                "macro_recall": round(m_rec, 6),
                "macro_f1": round(m_f1, 6),
                "weighted_f1": round(w_f1, 6),
                "qwk": round(qwk, 6),
                "mae_kl": round(mae, 6),
                "within_1_kl_rate": round(within_1, 6),
                "under_prediction_count": n_under,
                "over_prediction_count": n_over,
                "mean_signed_error": round(mean_signed, 6),
                "val_macro_f1": round(float(val_winner["macro_f1"]), 6),
                "val_qwk": round(float(val_winner["qwk"]), 6),
                "random_seed": int(bundle["random_seed"]),
                "evaluation_date": datetime.now(tz_vn).isoformat(),
                "sklearn_version": sklearn.__version__,
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
            }
        ]
    )
    metrics_df.to_csv(res_dir / "test_metrics.csv", index=False)

    # 6. Compute & save per_class_metrics.csv
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_true, y_pred, labels=KL_CLASSES, zero_division=0
    )
    per_rows: List[Dict[str, object]] = []
    for idx, c in enumerate(KL_CLASSES):
        sub = detailed_df[detailed_df["true_label"] == c]
        sub_mis = sub[~sub["is_correct"]]
        if len(sub_mis) > 0:
            vc = sub_mis["pred_label"].value_counts()
            top_p = int(vc.index[0])
            top_n = int(vc.iloc[0])
            most_conf = f"KL-{top_p} ({top_n}/{len(sub)}, {top_n/len(sub)*100:.1f}%)"
        else:
            most_conf = "None"
        per_rows.append(
            {
                "kl_grade": f"KL-{c}",
                "kl_index": c,
                "clinical_name": KL_CLINICAL[c],
                "support": int(sup_c[idx]),
                "predicted_count": int((y_pred == c).sum()),
                "correct": int(sub["is_correct"].sum()),
                "misclassified": int((~sub["is_correct"]).sum()),
                "under_pred_count": int((sub["signed_error"] < 0).sum()),
                "over_pred_count": int((sub["signed_error"] > 0).sum()),
                "precision": round(float(prec_c[idx]), 6),
                "recall": round(float(rec_c[idx]), 6),
                "f1_score": round(float(f1_c[idx]), 6),
                "mean_pred_confidence": round(float(sub["pred_confidence"].mean()), 6),
                "most_common_confusion": most_conf,
            }
        )
    per_class_df = pd.DataFrame(per_rows)
    assert int(per_class_df["support"].sum()) == 1656
    assert int(per_class_df["correct"].sum()) == n_correct
    assert int(per_class_df["misclassified"].sum()) == n_mis
    per_class_df.to_csv(res_dir / "per_class_metrics.csv", index=False)

    # 7. Plot per-class performance
    plot_per_class_performance(per_class_df, fig_dir / "per_class_performance.png")

    print("=" * 72)
    print(f"TEST EVALUATION COMPLETE ({branch} | {model_name}, n={len(y_true)})")
    print("=" * 72)
    print(
        f"Accuracy={acc:.4f} | Macro-F1={m_f1:.4f} | Weighted-F1={w_f1:.4f} | "
        f"QWK={qwk:.4f} | MAE={mae:.4f} | Within±1={within_1*100:.2f}%"
    )
    print(
        f"Correct={n_correct} | Misclassified={n_mis} | "
        f"Under={n_under} ({n_under/n_mis*100:.2f}%) | Over={n_over} ({n_over/n_mis*100:.2f}%) | "
        f"Mean signed err={mean_signed:+.4f}"
    )
    print("\nPer-class summary:")
    print(
        per_class_df[
            ["kl_grade", "support", "correct", "precision", "recall", "f1_score", "most_common_confusion"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
