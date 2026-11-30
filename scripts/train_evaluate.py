#!/usr/bin/env python3
"""Train and evaluate 12 Machine Learning models (3 image branches x 4 algorithms)
for Knee Osteoarthritis Kellgren-Lawrence (KL 0-4) grading.

Strict protocol:
- Input audit of manifest.csv, split.csv, and features_{A,B,C}.csv (10 checks).
- Explicit merge by image_id (never by row order); zero patient_id leakage.
- Same train (5,778) / validation (826) / test (1,656) split for all models.
- Scaler fit ONLY on train (or train+validation for final refit) inside Pipeline.
- Model & hyperparameter selection strictly on Validation by Macro-F1
  (tie-break: higher QWK, lower MAE_KL, higher Accuracy).
- Test set evaluated EXACTLY ONCE on the locked best model retrained on Train+Val.
- Saves all required CSVs, confusion matrices, classification reports, figures,
  joblib model bundle + metadata, and verifies reload prediction parity.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RANDOM_SEED = 42
KL_CLASSES = [0, 1, 2, 3, 4]
KL_LABELS = [f"KL-{c}" for c in KL_CLASSES]
BRANCHES = ["A", "B", "C"]
BRANCH_DESCRIPTIONS = {
    "A": "A - Anh xam goc (224x224, khiem_xu_ly_anh.py)",
    "B": "B - Anh xam + CLAHE (224x224, khiem_xu_ly_anh.py)",
    "C": "C - Anh xam + CLAHE + loc nhieu Bilateral (224x224, chua cat ROI)",
}
BRANCH_SHORT_LABELS = {
    "A": "A: Ảnh gốc",
    "B": "B: CLAHE",
    "C": "C: CLAHE + Bilateral",
}
MODEL_ORDER = [
    "Logistic Regression",
    "KNN",
    "Decision Tree",
    "Gaussian Naive Bayes",
]
FORBIDDEN_FEATURE_COLS = {
    "image_id",
    "file_name",
    "relative_path",
    "patient_id",
    "kl_grade",
    "split",
    "knee_side",
    "source_split",
    "status",
    "sha256",
    "width",
    "height",
    "channels",
    "image_format",
    "file_size",
}


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def get_library_versions() -> Dict[str, str]:
    import matplotlib as mpl
    import scipy
    import sklearn

    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "matplotlib": mpl.__version__,
        "seaborn": sns.__version__,
    }
    for mod_name in ("cv2", "skimage", "PIL"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = "not_installed"
    return versions


def audit_and_load_inputs(
    manifest_path: Path,
    split_path: Path,
    features_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], List[str], Dict[str, Any]]:
    """Run all 10 mandatory input integrity checks and load feature tables."""
    print("=" * 72)
    print("STEP 1: INPUT AUDIT (10 CHECKS)")
    print("=" * 72)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest file: {manifest_path}")
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing split file: {split_path}")

    manifest = pd.read_csv(
        manifest_path, dtype={"image_id": str, "patient_id": str}
    )
    split_df = pd.read_csv(
        split_path, dtype={"image_id": str, "patient_id": str}
    )

    if "status" in manifest.columns:
        bad_status = manifest[manifest["status"] != "ok"]
        assert len(bad_status) == 0, f"Found {len(bad_status)} non-ok manifest rows"

    # Check 1 & 5: unique image_id, no missing values
    assert manifest["image_id"].notna().all() and manifest["image_id"].is_unique, (
        "manifest.csv has missing or duplicate image_id"
    )
    assert split_df["image_id"].notna().all() and split_df["image_id"].is_unique, (
        "split.csv has missing or duplicate image_id"
    )

    # Check 3 & 4: valid KL grades (0..4) and valid split values
    manifest["kl_grade"] = manifest["kl_grade"].astype(int)
    split_df["kl_grade"] = split_df["kl_grade"].astype(int)
    assert set(manifest["kl_grade"].unique()).issubset(set(KL_CLASSES)), (
        f"Invalid kl_grade in manifest: {manifest['kl_grade'].unique()}"
    )
    assert set(split_df["kl_grade"].unique()).issubset(set(KL_CLASSES)), (
        f"Invalid kl_grade in split: {split_df['kl_grade'].unique()}"
    )
    valid_splits = {"train", "validation", "test"}
    assert set(split_df["split"].unique()) == valid_splits, (
        f"Unexpected split values: {split_df['split'].unique()}"
    )

    # Check 8 & 9: explicit merge by image_id (never row order)
    meta = manifest[["image_id", "patient_id", "kl_grade", "file_name"]].merge(
        split_df[["image_id", "patient_id", "kl_grade", "split"]],
        on="image_id",
        how="outer",
        suffixes=("_manifest", "_split"),
        validate="one_to_one",
    )
    assert len(meta) == len(manifest) == len(split_df), (
        f"ID mismatch between manifest ({len(manifest)}) and split ({len(split_df)})"
    )
    assert not meta.isna().any().any(), "Null values found after merging manifest & split"
    assert (meta["kl_grade_manifest"] == meta["kl_grade_split"]).all(), (
        "kl_grade mismatch between manifest.csv and split.csv"
    )
    assert (meta["patient_id_manifest"] == meta["patient_id_split"]).all(), (
        "patient_id mismatch between manifest.csv and split.csv"
    )
    meta = meta.rename(
        columns={
            "kl_grade_manifest": "kl_grade",
            "patient_id_manifest": "patient_id",
        }
    )[["image_id", "patient_id", "kl_grade", "split", "file_name"]].copy()

    # Check 10: zero patient_id leakage across splits
    split_patients = {
        sp: set(meta.loc[meta["split"] == sp, "patient_id"])
        for sp in ("train", "validation", "test")
    }
    ov_tv = split_patients["train"] & split_patients["validation"]
    ov_tt = split_patients["train"] & split_patients["test"]
    ov_vt = split_patients["validation"] & split_patients["test"]
    assert len(ov_tv) == 0 and len(ov_tt) == 0 and len(ov_vt) == 0, (
        f"Patient leakage detected! tv={len(ov_tv)}, tt={len(ov_tt)}, vt={len(ov_vt)}"
    )

    expected_ids = set(meta["image_id"])
    branch_dfs: Dict[str, pd.DataFrame] = {}
    feature_cols_ref: List[str] | None = None
    feature_diagnostics: Dict[str, Any] = {}

    for branch in BRANCHES:
        fpath = features_dir / f"features_{branch}.csv"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing feature file for branch {branch}: {fpath}")
        df = pd.read_csv(fpath, dtype={"image_id": str, "patient_id": str})

        # Check 1, 2, 5: unique image_id and exact set equality across branches & metadata
        assert "image_id" in df.columns, f"features_{branch}.csv missing image_id column"
        assert df["image_id"].notna().all() and df["image_id"].is_unique, (
            f"features_{branch}.csv has missing or duplicate image_id"
        )
        assert set(df["image_id"]) == expected_ids, (
            f"features_{branch}.csv image_id set does not match manifest/split"
        )
        assert len(df) == len(meta), (
            f"features_{branch}.csv row count {len(df)} != {len(meta)}"
        )

        # Cross-verify embedded metadata columns if present, then drop before X
        if "kl_grade" in df.columns:
            tmp_chk = df[["image_id", "kl_grade"]].merge(
                meta[["image_id", "kl_grade"]],
                on="image_id",
                suffixes=("_feat", "_meta"),
                validate="one_to_one",
            )
            assert (
                tmp_chk["kl_grade_feat"].astype(int) == tmp_chk["kl_grade_meta"]
            ).all(), f"kl_grade mismatch in features_{branch}.csv"
        if "split" in df.columns:
            tmp_chk = df[["image_id", "split"]].merge(
                meta[["image_id", "split"]],
                on="image_id",
                suffixes=("_feat", "_meta"),
                validate="one_to_one",
            )
            assert (tmp_chk["split_feat"] == tmp_chk["split_meta"]).all(), (
                f"split mismatch in features_{branch}.csv"
            )
        if "patient_id" in df.columns:
            tmp_chk = df[["image_id", "patient_id"]].merge(
                meta[["image_id", "patient_id"]],
                on="image_id",
                suffixes=("_feat", "_meta"),
                validate="one_to_one",
            )
            assert (tmp_chk["patient_id_feat"] == tmp_chk["patient_id_meta"]).all(), (
                f"patient_id mismatch in features_{branch}.csv"
            )

        # Check 7: identify purely numeric feature columns, ensure ZERO forbidden columns
        feat_cols = [c for c in df.columns if c not in FORBIDDEN_FEATURE_COLS]
        assert len(feat_cols) > 0, f"No feature columns found in features_{branch}.csv"
        assert not (set(feat_cols) & FORBIDDEN_FEATURE_COLS), (
            f"Forbidden non-feature columns leaked into X for branch {branch}"
        )
        for c in feat_cols:
            assert pd.api.types.is_numeric_dtype(df[c]), (
                f"Non-numeric feature column {c} in branch {branch}"
            )

        if feature_cols_ref is None:
            feature_cols_ref = feat_cols
        else:
            assert feat_cols == feature_cols_ref, (
                f"Feature column schema mismatch in branch {branch}"
            )

        # Check 8: merge explicitly by image_id with authoritative meta table
        merged = meta.merge(
            df[["image_id"] + feat_cols],
            on="image_id",
            how="inner",
            validate="one_to_one",
        )
        assert len(merged) == len(meta)

        # Check 6: no NaN or Inf in features
        X_vals = merged[feat_cols].to_numpy(dtype=np.float64)
        n_nan = int(np.isnan(X_vals).sum())
        n_inf = int(np.isinf(X_vals).sum())
        assert n_nan == 0 and n_inf == 0, (
            f"Branch {branch} has {n_nan} NaN and {n_inf} Inf values!"
        )

        # Feature anomaly diagnostics (especially for Gaussian NB)
        col_stds = X_vals.std(axis=0)
        n_zero_var = int((col_stds == 0.0).sum())
        n_near_zero_var = int((col_stds < 1e-6).sum())
        hog_cols = [c for c in feat_cols if c.startswith("hog_")]
        glcm_cols = [c for c in feat_cols if c.startswith("glcm_")]
        feature_diagnostics[branch] = {
            "n_rows": int(len(merged)),
            "n_features": int(len(feat_cols)),
            "n_hog_features": int(len(hog_cols)),
            "n_glcm_features": int(len(glcm_cols)),
            "n_nan": n_nan,
            "n_inf": n_inf,
            "min_value": float(X_vals.min()),
            "max_value": float(X_vals.max()),
            "mean_value": float(X_vals.mean()),
            "std_value": float(X_vals.std()),
            "n_zero_var_cols": n_zero_var,
            "n_near_zero_var_cols_lt_1e6": n_near_zero_var,
            "glcm_min": float(merged[glcm_cols].to_numpy().min()) if glcm_cols else None,
            "glcm_max": float(merged[glcm_cols].to_numpy().max()) if glcm_cols else None,
            "hog_min": float(merged[hog_cols].to_numpy().min()) if hog_cols else None,
            "hog_max": float(merged[hog_cols].to_numpy().max()) if hog_cols else None,
        }
        branch_dfs[branch] = merged
        print(
            f"[PASS] Branch {branch}: {len(merged)} rows x {len(feat_cols)} features | "
            f"NaN={n_nan}, Inf={n_inf}, zero_var={n_zero_var}, "
            f"range=[{X_vals.min():.4f}, {X_vals.max():.4f}]"
        )

    assert feature_cols_ref is not None
    split_counts = meta["split"].value_counts().to_dict()
    class_by_split = {
        sp: meta.loc[meta["split"] == sp, "kl_grade"]
        .value_counts()
        .sort_index()
        .to_dict()
        for sp in ("train", "validation", "test")
    }
    audit_report = {
        "n_total_images": int(len(meta)),
        "n_unique_patients": int(meta["patient_id"].nunique()),
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "patient_counts_by_split": {k: len(v) for k, v in split_patients.items()},
        "patient_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "class_distribution_by_split": {
            sp: {str(k): int(v) for k, v in d.items()}
            for sp, d in class_by_split.items()
        },
        "n_features": int(len(feature_cols_ref)),
        "feature_diagnostics": feature_diagnostics,
        "all_10_checks_passed": True,
    }
    print(
        f"[PASS] All 10 input checks passed! Splits: {split_counts} | "
        f"Patients: {audit_report['patient_counts_by_split']} | Leakage: 0"
    )
    return meta, branch_dfs, feature_cols_ref, audit_report


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae_kl": float(mean_absolute_error(y_true, y_pred)),
    }


def build_estimator(
    model_name: str, params: Dict[str, Any], n_train: int
) -> Tuple[Any, Dict[str, Any]]:
    """Build fresh pipeline/estimator with exact required preprocessing & seed."""
    effective_params = dict(params)
    if model_name == "Logistic Regression":
        clf = LogisticRegression(
            C=params["C"],
            solver="lbfgs",
            max_iter=params["max_iter"],
            random_state=RANDOM_SEED,
        )
        est = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    elif model_name == "KNN":
        k_req = int(params["n_neighbors"])
        k_eff = min(k_req, n_train)
        if k_eff != k_req:
            effective_params["n_neighbors_adjusted"] = k_eff
        clf = KNeighborsClassifier(
            n_neighbors=k_eff,
            metric=params["metric"],
            n_jobs=-1,
        )
        est = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    elif model_name == "Decision Tree":
        est = DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=RANDOM_SEED,
        )
    elif model_name == "Gaussian Naive Bayes":
        est = GaussianNB(var_smoothing=params["var_smoothing"])
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return est, effective_params


def get_param_grids() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "Logistic Regression": [
            {"C": 0.1, "solver": "lbfgs", "max_iter": 5000},
            {"C": 1.0, "solver": "lbfgs", "max_iter": 5000},
            {"C": 10.0, "solver": "lbfgs", "max_iter": 5000},
        ],
        "KNN": [
            {"n_neighbors": k, "metric": m}
            for m in ("euclidean", "cosine")
            for k in (3, 7, 15)
        ],
        "Decision Tree": [
            {"max_depth": d, "min_samples_leaf": leaf}
            for d in (5, 10, 20)
            for leaf in (1, 2, 5)
        ],
        "Gaussian Naive Bayes": [
            {"var_smoothing": 1e-9},
            {"var_smoothing": 1e-7},
        ],
    }


def selection_key(row: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Primary: Macro-F1 desc; tie-break: QWK desc, MAE_KL asc, Accuracy desc."""
    return (
        float(row["macro_f1"]),
        float(row["qwk"]),
        -float(row["mae_kl"]),
        float(row["accuracy"]),
    )


def save_confusion_matrix_artifacts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    csv_path: Path,
    png_path: Path,
) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=KL_CLASSES)
    cm_df = pd.DataFrame(cm, index=KL_LABELS, columns=KL_LABELS)
    cm_df.to_csv(csv_path)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, np.maximum(row_sums, 1)) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=KL_LABELS,
        yticklabels=KL_LABELS,
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Tỷ lệ theo lớp thực tế (%)"},
        linewidths=0.6,
        linecolor="#E5E7EB",
        ax=ax,
    )
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Nhãn dự đoán (Predicted KL Grade)", fontsize=10.5)
    ax.set_ylabel("Nhãn thực tế (True KL Grade)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cm


def plot_metric_comparison(
    val_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    title: str,
    out_path: Path,
    y_min: float = 0.0,
    y_max: float | None = None,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    palette = {"A": "#2563EB", "B": "#059669", "C": "#D97706"}
    x = np.arange(len(MODEL_ORDER))
    width = 0.25

    best_idx = val_df[metric_col].idxmax()
    best_branch = val_df.loc[best_idx, "branch"]
    best_model = val_df.loc[best_idx, "model"]

    for idx_b, branch in enumerate(BRANCHES):
        sub = (
            val_df[val_df["branch"] == branch]
            .set_index("model")
            .loc[MODEL_ORDER]
        )
        vals = sub[metric_col].to_numpy()
        offset = (idx_b - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=BRANCH_SHORT_LABELS[branch],
            color=palette[branch],
            edgecolor="#1F2937",
            linewidth=0.6,
        )
        for idx_m, bar in enumerate(bars):
            h = bar.get_height()
            is_top = (branch == best_branch) and (MODEL_ORDER[idx_m] == best_model)
            if is_top:
                bar.set_edgecolor("#111827")
                bar.set_linewidth(1.8)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.4f}" + (" *" if is_top else ""),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if is_top else "normal",
                color="#111827",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, fontsize=10.5, fontweight="bold")
    ax.set_ylabel(metric_label, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    top_val = float(val_df[metric_col].max())
    if y_max is None:
        y_max = min(1.0, max(0.55, top_val + 0.12))
    ax.set_ylim(y_min, y_max)
    ax.legend(title="Phiên bản ảnh", frameon=True, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.text(
        0.99,
        0.01,
        "* Giá trị cao nhất trên Validation (theo chỉ số tương ứng)",
        ha="right",
        fontsize=8.5,
        color="#4B5563",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_test_metrics(
    report_dict: Dict[str, Any],
    title: str,
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    metrics = ["precision", "recall", "f1-score"]
    metric_labels = ["Precision", "Recall", "F1-score"]
    colors = ["#2563EB", "#059669", "#D97706"]
    x = np.arange(len(KL_CLASSES))
    width = 0.25

    supports = [int(report_dict[str(c)]["support"]) for c in KL_CLASSES]
    for i, (m, lbl, col) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [float(report_dict[str(c)][m]) for c in KL_CLASSES]
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width=width * 0.92,
            label=lbl,
            color=col,
            edgecolor="#1F2937",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"KL-{c}\n(n={n})" for c, n in zip(KL_CLASSES, supports)], fontsize=10
    )
    ax.set_ylabel("Giá trị chỉ số", fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=True, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_supplementary_class_weight(
    branch_dfs: Dict[str, pd.DataFrame],
    feature_cols: List[str],
    out_csv: Path,
) -> pd.DataFrame:
    """Separate Validation-only diagnostic comparing class_weight='balanced'.

    Does NOT alter or contaminate the 12 core unweighted experiments or Test selection.
    """
    rows: List[Dict[str, Any]] = []
    for branch in BRANCHES:
        df = branch_dfs[branch]
        tr = df[df["split"] == "train"]
        va = df[df["split"] == "validation"]
        X_tr = tr[feature_cols].to_numpy(dtype=np.float32)
        y_tr = tr["kl_grade"].to_numpy(dtype=int)
        X_va = va[feature_cols].to_numpy(dtype=np.float32)
        y_va = va["kl_grade"].to_numpy(dtype=int)

        # Balanced Logistic Regression (C = 0.1, 1.0, 10.0)
        for c_val in (0.1, 1.0, 10.0):
            est = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=c_val,
                            solver="lbfgs",
                            max_iter=5000,
                            class_weight="balanced",
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            )
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                est.fit(X_tr, y_tr)
            train_time = time.perf_counter() - t0
            t1 = time.perf_counter()
            y_pred = est.predict(X_va)
            pred_time = time.perf_counter() - t1
            m = compute_metrics(y_va, y_pred)
            rows.append(
                {
                    "branch": branch,
                    "model": "Logistic Regression (class_weight=balanced)",
                    "params": json.dumps({"C": c_val, "class_weight": "balanced"}),
                    **m,
                    "train_time": round(train_time, 4),
                    "predict_time": round(pred_time, 4),
                    "convergence_warnings": len(caught),
                }
            )

        # Balanced Decision Tree (max_depth = 5, 10, 20; min_samples_leaf = 5)
        for depth in (5, 10, 20):
            est = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            )
            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            train_time = time.perf_counter() - t0
            t1 = time.perf_counter()
            y_pred = est.predict(X_va)
            pred_time = time.perf_counter() - t1
            m = compute_metrics(y_va, y_pred)
            rows.append(
                {
                    "branch": branch,
                    "model": "Decision Tree (class_weight=balanced)",
                    "params": json.dumps(
                        {
                            "max_depth": depth,
                            "min_samples_leaf": 5,
                            "class_weight": "balanced",
                        }
                    ),
                    **m,
                    "train_time": round(train_time, 4),
                    "predict_time": round(pred_time, 4),
                    "convergence_warnings": 0,
                }
            )

    supp_df = pd.DataFrame(rows)
    supp_df.to_csv(out_csv, index=False)
    return supp_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 12 ML experiments (A/B/C x 4 models) + locked Test evaluation"
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/metadata/manifest.csv")
    )
    parser.add_argument(
        "--split", type=Path, default=Path("data/metadata/split.csv")
    )
    parser.add_argument("--features-dir", type=Path, default=Path("features"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    run_start = time.perf_counter()
    tz_vn = timezone(timedelta(hours=7))
    run_date_iso = datetime.now(tz_vn).isoformat()
    lib_versions = get_library_versions()

    # Prepare output directories
    cm_dir = args.results_dir / "confusion_matrices"
    fig_dir = args.results_dir / "figures"
    cr_dir = args.results_dir / "classification_reports"
    for d in (args.results_dir, cm_dir, fig_dir, cr_dir, args.models_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Input audit & loading
    meta, branch_dfs, feature_cols, audit_report = audit_and_load_inputs(
        args.manifest, args.split, args.features_dir
    )
    with (args.results_dir / "input_audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    # 2. Run all 12 experiments (hyperparameter tuning strictly on Train -> Validation)
    print("\n" + "=" * 72)
    print("STEP 2: RUNNING 12 EXPERIMENTS (TRAIN -> VALIDATION)")
    print("=" * 72)

    param_grids = get_param_grids()
    hyper_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    best_model_rows: List[Dict[str, Any]] = []
    val_best_predictions: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for branch in BRANCHES:
        df = branch_dfs[branch]
        tr_df = df[df["split"] == "train"]
        va_df = df[df["split"] == "validation"]
        X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
        y_tr = tr_df["kl_grade"].to_numpy(dtype=int)
        X_va = va_df[feature_cols].to_numpy(dtype=np.float32)
        y_va = va_df["kl_grade"].to_numpy(dtype=int)

        for model_name in MODEL_ORDER:
            candidates: List[Dict[str, Any]] = []
            for params in param_grids[model_name]:
                est, eff_params = build_estimator(model_name, params, len(X_tr))

                t0 = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    est.fit(X_tr, y_tr)
                train_time = time.perf_counter() - t0

                t1 = time.perf_counter()
                y_pred = est.predict(X_va)
                pred_time = time.perf_counter() - t1

                conv_warns = [
                    w for w in caught if issubclass(w.category, ConvergenceWarning)
                ]
                n_iter_info = None
                if model_name == "Logistic Regression":
                    n_iter_info = int(np.max(est.named_steps["clf"].n_iter_))

                metrics = compute_metrics(y_va, y_pred)
                rec = {
                    "branch": branch,
                    "model": model_name,
                    "params": json.dumps(eff_params, sort_keys=True),
                    "params_dict": eff_params,
                    **metrics,
                    "train_time": round(train_time, 4),
                    "predict_time": round(pred_time, 4),
                    "convergence_warnings": len(conv_warns),
                    "n_iter": n_iter_info,
                    "y_pred": y_pred,
                }
                candidates.append(rec)
                hyper_rows.append(
                    {
                        "branch": branch,
                        "model": model_name,
                        "params": rec["params"],
                        "accuracy": round(metrics["accuracy"], 6),
                        "macro_precision": round(metrics["macro_precision"], 6),
                        "macro_recall": round(metrics["macro_recall"], 6),
                        "macro_f1": round(metrics["macro_f1"], 6),
                        "weighted_f1": round(metrics["weighted_f1"], 6),
                        "qwk": round(metrics["qwk"], 6),
                        "mae_kl": round(metrics["mae_kl"], 6),
                        "train_time": rec["train_time"],
                        "predict_time": rec["predict_time"],
                        "convergence_warnings": rec["convergence_warnings"],
                        "n_iter": n_iter_info if n_iter_info is not None else "",
                    }
                )

            # Pick best hyperparameter config for this (branch, model) strictly on Val
            candidates_sorted = sorted(candidates, key=selection_key, reverse=True)
            best = candidates_sorted[0]
            tie_count = sum(
                1
                for c in candidates_sorted
                if np.isclose(c["macro_f1"], best["macro_f1"], atol=1e-12)
            )

            print(
                f"Branch {branch} | {model_name:20s} | "
                f"Acc={best['accuracy']:.4f} | Macro-F1={best['macro_f1']:.4f} | "
                f"QWK={best['qwk']:.4f} | MAE={best['mae_kl']:.4f} | "
                f"params={best['params']} | conv_warn={best['convergence_warnings']}"
            )

            val_rows.append(
                {
                    "branch": branch,
                    "model": model_name,
                    "best_params": best["params"],
                    "accuracy": round(best["accuracy"], 6),
                    "macro_precision": round(best["macro_precision"], 6),
                    "macro_recall": round(best["macro_recall"], 6),
                    "macro_f1": round(best["macro_f1"], 6),
                    "weighted_f1": round(best["weighted_f1"], 6),
                    "qwk": round(best["qwk"], 6),
                    "mae_kl": round(best["mae_kl"], 6),
                    "train_time": best["train_time"],
                    "predict_time": best["predict_time"],
                }
            )
            best_model_rows.append(
                {
                    "branch": branch,
                    "branch_description": BRANCH_DESCRIPTIONS[branch],
                    "model": model_name,
                    "best_params": best["params"],
                    "val_macro_f1": round(best["macro_f1"], 6),
                    "val_qwk": round(best["qwk"], 6),
                    "val_accuracy": round(best["accuracy"], 6),
                    "val_mae_kl": round(best["mae_kl"], 6),
                    "convergence_warnings": best["convergence_warnings"],
                    "macro_f1_ties_in_grid": tie_count,
                }
            )
            val_best_predictions[(branch, model_name)] = {
                "y_true": y_va,
                "y_pred": best["y_pred"],
                "best_record": best,
            }

            # Save confusion matrix and classification report for every (branch, model) on Val
            slug = f"{branch}_{slugify(model_name)}"
            save_confusion_matrix_artifacts(
                y_va,
                best["y_pred"],
                title=f"Validation Confusion Matrix — {BRANCH_SHORT_LABELS[branch]} | {model_name}",
                csv_path=cm_dir / f"cm_val_{slug}.csv",
                png_path=cm_dir / f"cm_val_{slug}.png",
            )
            cr_dict = classification_report(
                y_va, best["y_pred"], labels=KL_CLASSES, output_dict=True, zero_division=0
            )
            cr_txt = classification_report(
                y_va,
                best["y_pred"],
                labels=KL_CLASSES,
                target_names=KL_LABELS,
                digits=4,
                zero_division=0,
            )
            with (cr_dir / f"report_val_{slug}.json").open("w", encoding="utf-8") as f:
                json.dump(cr_dict, f, indent=2)
            with (cr_dir / f"report_val_{slug}.txt").open("w", encoding="utf-8") as f:
                f.write(cr_txt)

    # Save required CSV tables
    hyper_df = pd.DataFrame(hyper_rows)
    val_df = pd.DataFrame(val_rows)
    best_models_df = pd.DataFrame(best_model_rows)

    assert len(val_df) == 12, f"Expected exactly 12 rows in validation_results.csv, got {len(val_df)}"
    hyper_df.to_csv(args.results_dir / "hyperparameter_results.csv", index=False)
    val_df.to_csv(args.results_dir / "validation_results.csv", index=False)
    best_models_df.to_csv(args.results_dir / "best_models.csv", index=False)

    # 3. Lock OVERALL best model strictly by Validation Macro-F1 (tie-break: QWK)
    print("\n" + "=" * 72)
    print("STEP 3: LOCK BEST MODEL ON VALIDATION -> RETRAIN ON TRAIN+VAL -> TEST ONCE")
    print("=" * 72)

    ranked_12 = sorted(val_rows, key=selection_key, reverse=True)
    winner = ranked_12[0]
    overall_ties = [
        r
        for r in ranked_12
        if np.isclose(r["macro_f1"], winner["macro_f1"], atol=1e-12)
    ]
    best_branch = winner["branch"]
    best_model_name = winner["model"]
    best_params_dict = json.loads(winner["best_params"])

    print(
        f"LOCKED WINNER (Validation): Branch={best_branch}, Model={best_model_name}, "
        f"Params={best_params_dict}, Val Macro-F1={winner['macro_f1']:.4f}, "
        f"Val QWK={winner['qwk']:.4f}, Ties={len(overall_ties)}"
    )

    # Copy/save best model validation confusion matrix to results/figures/
    best_val_pack = val_best_predictions[(best_branch, best_model_name)]
    save_confusion_matrix_artifacts(
        best_val_pack["y_true"],
        best_val_pack["y_pred"],
        title=(
            f"Validation Confusion Matrix — Best Model\n"
            f"{BRANCH_SHORT_LABELS[best_branch]} | {best_model_name} "
            f"(Macro-F1={winner['macro_f1']:.4f}, QWK={winner['qwk']:.4f})"
        ),
        csv_path=cm_dir / "best_model_confusion_matrix_val.csv",
        png_path=fig_dir / "best_model_confusion_matrix_val.png",
    )

    # Retrain on Train + Validation, evaluate EXACTLY ONCE on Test
    win_df = branch_dfs[best_branch]
    trainval_df = win_df[win_df["split"].isin(["train", "validation"])].copy()
    test_df = win_df[win_df["split"] == "test"].copy()

    # Final safety assertion: zero patient overlap between train+val and test
    assert (
        len(set(trainval_df["patient_id"]) & set(test_df["patient_id"])) == 0
    ), "Patient leakage between Train+Val and Test!"
    assert len(trainval_df) == 5778 + 826 and len(test_df) == 1656

    X_trainval = trainval_df[feature_cols].to_numpy(dtype=np.float32)
    y_trainval = trainval_df["kl_grade"].to_numpy(dtype=int)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["kl_grade"].to_numpy(dtype=int)

    final_est, final_eff_params = build_estimator(
        best_model_name, best_params_dict, len(X_trainval)
    )
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught_final:
        warnings.simplefilter("always", ConvergenceWarning)
        final_est.fit(X_trainval, y_trainval)
    final_train_time = time.perf_counter() - t0
    final_conv_warns = [
        w for w in caught_final if issubclass(w.category, ConvergenceWarning)
    ]

    t1 = time.perf_counter()
    y_pred_test = final_est.predict(X_test)
    final_pred_time = time.perf_counter() - t1

    test_metrics = compute_metrics(y_test, y_pred_test)
    test_cr_dict = classification_report(
        y_test, y_pred_test, labels=KL_CLASSES, output_dict=True, zero_division=0
    )
    test_cr_txt = classification_report(
        y_test,
        y_pred_test,
        labels=KL_CLASSES,
        target_names=KL_LABELS,
        digits=4,
        zero_division=0,
    )

    print(
        f"FINAL TEST RESULT (evaluated once on n={len(y_test)}):\n"
        f"  Accuracy        = {test_metrics['accuracy']:.4f}\n"
        f"  Macro Precision = {test_metrics['macro_precision']:.4f}\n"
        f"  Macro Recall    = {test_metrics['macro_recall']:.4f}\n"
        f"  Macro-F1        = {test_metrics['macro_f1']:.4f}\n"
        f"  Weighted-F1     = {test_metrics['weighted_f1']:.4f}\n"
        f"  QWK             = {test_metrics['qwk']:.4f}\n"
        f"  MAE (KL)        = {test_metrics['mae_kl']:.4f}\n"
        f"  Train+Val time  = {final_train_time:.3f}s | Test predict time = {final_pred_time:.4f}s\n"
        f"  Conv warnings   = {len(final_conv_warns)}"
    )
    print("\nTest Classification Report:\n" + test_cr_txt)

    # Save test_predictions.csv with exact required columns
    test_pred_df = pd.DataFrame(
        {
            "image_id": test_df["image_id"].to_numpy(),
            "branch": best_branch,
            "model": best_model_name,
            "y_true": y_test,
            "y_pred": y_pred_test,
            "is_correct": (y_test == y_pred_test),
            "absolute_error": np.abs(y_test - y_pred_test),
        }
    )
    assert test_pred_df["image_id"].is_unique and len(test_pred_df) == len(test_df)
    test_pred_df.to_csv(args.results_dir / "test_predictions.csv", index=False)

    # Save Test confusion matrix & classification report
    test_cm = save_confusion_matrix_artifacts(
        y_test,
        y_pred_test,
        title=(
            f"Final Test Confusion Matrix — Best Model (Retrained on Train+Val)\n"
            f"{BRANCH_SHORT_LABELS[best_branch]} | {best_model_name} "
            f"(Macro-F1={test_metrics['macro_f1']:.4f}, QWK={test_metrics['qwk']:.4f})"
        ),
        csv_path=cm_dir / "best_model_confusion_matrix_test.csv",
        png_path=fig_dir / "best_model_confusion_matrix_test.png",
    )
    with (cr_dir / "report_test_best_model.json").open("w", encoding="utf-8") as f:
        json.dump(test_cr_dict, f, indent=2)
    with (cr_dir / "report_test_best_model.txt").open("w", encoding="utf-8") as f:
        f.write(test_cr_txt)

    # 4. Save model bundle & verify reload parity (Section 9)
    print("\n" + "=" * 72)
    print("STEP 4: SAVE BEST MODEL & VERIFY RELOAD PREDICTIONS")
    print("=" * 72)

    model_metadata = {
        "model_name": best_model_name,
        "branch": best_branch,
        "branch_description": BRANCH_DESCRIPTIONS[best_branch],
        "best_params": final_eff_params,
        "feature_info": {
            "n_features": len(feature_cols),
            "n_hog_features": sum(1 for c in feature_cols if c.startswith("hog_")),
            "n_glcm_features": sum(1 for c in feature_cols if c.startswith("glcm_")),
            "feature_columns": feature_cols,
            "extractor_source": "notebooks/03_An_TrichDacTrung.ipynb",
            "image_pipeline_source": "khiem_xu_ly_anh.py",
        },
        "classes": KL_CLASSES,
        "library_versions": lib_versions,
        "random_seed": RANDOM_SEED,
        "run_date": run_date_iso,
        "selection_rule": "max(validation macro_f1), tie-break: max(qwk), min(mae_kl), max(accuracy)",
        "overall_macro_f1_ties": len(overall_ties),
        "trained_on": "train+validation",
        "n_train_val_samples": int(len(y_trainval)),
        "n_test_samples": int(len(y_test)),
        "final_train_time_sec": round(final_train_time, 4),
        "final_predict_time_sec": round(final_pred_time, 4),
        "final_convergence_warnings": len(final_conv_warns),
        "validation_metrics": {
            k: winner[k]
            for k in (
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "qwk",
                "mae_kl",
            )
        },
        "test_metrics": {k: round(v, 6) for k, v in test_metrics.items()},
    }

    model_bundle = {
        "estimator": final_est,
        **model_metadata,
    }
    model_path = args.models_dir / "best_model.joblib"
    joblib.dump(model_bundle, model_path, compress=3)

    # Reload and verify exact prediction equality
    reloaded = joblib.load(model_path)
    X_test_reloaded = test_df[reloaded["feature_info"]["feature_columns"]].to_numpy(
        dtype=np.float32
    )
    y_pred_reloaded = reloaded["estimator"].predict(X_test_reloaded)
    reload_exact_match = bool(np.array_equal(y_pred_reloaded, y_pred_test))
    assert reload_exact_match, "Reloaded model predictions do NOT match original!"
    model_metadata["reload_verification_passed"] = reload_exact_match
    model_metadata["model_file_size_bytes"] = int(model_path.stat().st_size)

    with (args.models_dir / "best_model_metadata.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(model_metadata, f, indent=2, ensure_ascii=False)

    print(
        f"[PASS] Saved {model_path} ({model_path.stat().st_size / 1024:.1f} KB) | "
        f"Reload exact prediction match: {reload_exact_match}"
    )

    # Save test summary JSON
    test_summary = {
        **{k: v for k, v in model_metadata.items() if k != "feature_info"},
        "n_features": len(feature_cols),
        "test_confusion_matrix": test_cm.tolist(),
        "test_classification_report": test_cr_dict,
    }
    with (args.results_dir / "test_summary.json").open("w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2, ensure_ascii=False)

    # 5. Generate comparison figures (Section 7 File 4)
    print("\n" + "=" * 72)
    print("STEP 5: GENERATING FIGURES")
    print("=" * 72)

    plot_metric_comparison(
        val_df,
        metric_col="macro_f1",
        metric_label="Macro-F1 (Validation)",
        title="So sánh Macro-F1 trên Validation của 12 mô hình (3 nhánh ảnh × 4 thuật toán)",
        out_path=fig_dir / "macro_f1_comparison.png",
    )
    plot_metric_comparison(
        val_df,
        metric_col="accuracy",
        metric_label="Accuracy (Validation)",
        title="So sánh Accuracy trên Validation của 12 mô hình (3 nhánh ảnh × 4 thuật toán)",
        out_path=fig_dir / "accuracy_comparison.png",
    )
    plot_metric_comparison(
        val_df,
        metric_col="qwk",
        metric_label="Quadratic Weighted Kappa — QWK (Validation)",
        title="So sánh QWK trên Validation của 12 mô hình (3 nhánh ảnh × 4 thuật toán)",
        out_path=fig_dir / "qwk_comparison.png",
        y_min=min(0.0, float(val_df["qwk"].min()) - 0.05),
    )
    plot_per_class_test_metrics(
        test_cr_dict,
        title=(
            f"Precision / Recall / F1 theo từng lớp KL trên Test — "
            f"{BRANCH_SHORT_LABELS[best_branch]} | {best_model_name}"
        ),
        out_path=fig_dir / "per_class_metrics_test.png",
    )

    # 6. Separate supplementary Validation-only diagnostic for class_weight='balanced'
    print("\n" + "=" * 72)
    print("STEP 6: SUPPLEMENTARY DIAGNOSTIC (class_weight='balanced', VAL ONLY)")
    print("=" * 72)
    supp_df = run_supplementary_class_weight(
        branch_dfs, feature_cols, args.results_dir / "supplementary_class_weight.csv"
    )
    print(
        supp_df.sort_values("macro_f1", ascending=False)
        .head(6)[["branch", "model", "params", "accuracy", "macro_f1", "qwk", "mae_kl"]]
        .to_string(index=False)
    )

    total_elapsed = time.perf_counter() - run_start
    print(f"\nALL DONE in {total_elapsed:.1f}s!")


if __name__ == "__main__":
    main()
