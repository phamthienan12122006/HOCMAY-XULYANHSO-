#!/usr/bin/env python3
"""Sync real ML experimental artifacts into report_latex/:
- Copies final comparison charts & confusion matrices from results/figures/.
- Generates exact LaTeX tables directly from CSV/JSON outputs (zero manual transcription).
- Selects 6 real misclassified Test images (3 adjacent |err|=1, 3 multi-grade |err|>=2)
  and builds the A | B | C+ROI error analysis figure + summary report.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
LATEX = REPO / "report_latex"
TABLES = LATEX / "tables"
FIGS = LATEX / "figures"

BRANCH_LABEL_TEX = {
    "A": "A (Gốc)",
    "B": "B (CLAHE)",
    "C": "C (CLAHE+BF)",
}


def fmt_vn(val: float, digits: int = 4) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def fmt_params_tex(model: str, params_json: str) -> str:
    d = json.loads(params_json)
    if model == "Logistic Regression":
        return f"$C={str(d['C']).replace('.', '{,}')}$"
    if model == "KNN":
        return f"$k={d['n_neighbors']}$, {d['metric']}"
    if model == "Decision Tree":
        return f"depth={d['max_depth']}, leaf={d['min_samples_leaf']}"
    if model == "Gaussian Naive Bayes":
        vs = d["var_smoothing"]
        exp = int(round(np.log10(vs)))
        return f"$\\epsilon=10^{{{exp}}}$"
    return params_json.replace("_", "\\_")


def copy_ml_figures() -> None:
    eval_figs = REPO / "evaluation_test" / "figures"
    mapping = [
        (RESULTS / "figures/macro_f1_comparison.png", FIGS / "results/macro_f1_comparison.png"),
        (RESULTS / "figures/accuracy_comparison.png", FIGS / "results/accuracy_comparison.png"),
        (RESULTS / "figures/qwk_comparison.png", FIGS / "results/qwk_comparison.png"),
        (RESULTS / "figures/per_class_metrics_test.png", FIGS / "results/per_class_metrics_test.png"),
        (RESULTS / "figures/best_model_confusion_matrix_val.png", FIGS / "confusion_matrix/best_model_confusion_matrix_val.png"),
        (RESULTS / "figures/best_model_confusion_matrix_test.png", FIGS / "confusion_matrix/best_model_confusion_matrix_test.png"),
        (eval_figs / "confusion_matrix_count.png", FIGS / "confusion_matrix/confusion_matrix_count.png"),
        (eval_figs / "confusion_matrix_normalized.png", FIGS / "confusion_matrix/confusion_matrix_normalized.png"),
        (eval_figs / "per_class_performance.png", FIGS / "results/per_class_performance.png"),
        (eval_figs / "error_analysis.png", FIGS / "results/error_analysis.png"),
        (eval_figs / "misclassified_gallery.png", FIGS / "results/misclassified_gallery.png"),
        (eval_figs / "preprocessing_comparison_errors.png", FIGS / "results/preprocessing_comparison_errors.png"),
    ]
    for src, dst in mapping:
        if not src.is_file():
            raise FileNotFoundError(f"Missing expected ML figure: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"[COPY] {src.name} -> {dst.relative_to(REPO)}")


def generate_validation_table() -> dict:
    val_df = pd.read_csv(RESULTS / "validation_results.csv")
    with (RESULTS / "test_summary.json").open(encoding="utf-8") as f:
        test_sum = json.load(f)

    win_b = test_sum["branch"]
    win_m = test_sum["model_name"]

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption[Kết quả Validation của 12 cấu hình mô hình (3 nhánh $\times$ 4 thuật toán)]{Kết quả 12 cấu hình trên tập Validation ($n=826$). Dòng tô nền đạt Macro-F1 cao nhất và được khóa để đánh giá Test.}",
        r"\label{tab:val_12_models}",
        r"\small",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\begin{tabularx}{\textwidth}{L{2.35cm}Y L{2.85cm}R{1.45cm}R{1.55cm}R{1.35cm}R{1.25cm}}",
        r"\toprule",
        r"\rowcolor{HCMUELightBlue}",
        r"\textbf{Nhánh ảnh} & \textbf{Thuật toán} & \textbf{Siêu tham số} & \textbf{Acc} & \textbf{Macro-F1} & \textbf{QWK} & \textbf{MAE} \\",
        r"\midrule",
    ]

    for idx, row in val_df.iterrows():
        b = row["branch"]
        m = row["model"]
        is_win = (b == win_b) and (m == win_m)
        pstr = fmt_params_tex(m, row["best_params"])
        prefix = r"\rowcolor{HCMUELightBlue} " if is_win else ""

        def wrap(val: str) -> str:
            return f"\\textbf{{{val}}}" if is_win else val

        acc_s = fmt_vn(float(row["accuracy"]))
        f1_s = fmt_vn(float(row["macro_f1"]))
        qwk_s = fmt_vn(float(row["qwk"]))
        mae_s = fmt_vn(float(row["mae_kl"]))
        line = (
            f"{prefix}{wrap(BRANCH_LABEL_TEX[b])} & {wrap(m)} & {pstr} & "
            f"{wrap(acc_s)} & {wrap(f1_s)} & {wrap(qwk_s)} & {wrap(mae_s)} \\\\"
        )
        lines.append(line)
        if idx in (3, 7):
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ])

    out = TABLES / "validation_12_models.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[TABLE] {out.relative_to(REPO)}")
    return test_sum


def generate_test_report_table(test_sum: dict) -> None:
    cr = test_sum["test_classification_report"]
    tm = test_sum["test_metrics"]

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption[Kết quả phân loại theo từng lớp KL trên tập Test độc lập]{Hiệu suất theo từng lớp KL của mô hình khóa (Nhánh A, Logistic Regression $C=0{,}1$) trên tập Test độc lập ($n=1.656$).}",
        r"\label{tab:test_class_report}",
        r"\small",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\begin{tabular}{L{3.7cm}R{2.1cm}R{2.1cm}R{2.1cm}R{2.3cm}}",
        r"\toprule",
        r"\rowcolor{HCMUELightBlue}",
        r"\textbf{Lớp / Tổng hợp} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-score} & \textbf{Số mẫu (Support)} \\",
        r"\midrule",
    ]
    names = [
        ("0", "KL-0 (Bình thường)"),
        ("1", "KL-1 (Nghi ngờ)"),
        ("2", "KL-2 (Nhẹ)"),
        ("3", "KL-3 (Trung bình)"),
        ("4", "KL-4 (Nặng)"),
    ]
    for k, lbl in names:
        r = cr[k]
        sup_s = f"{int(r['support']):,}".replace(",", ".")
        lines.append(
            f"{lbl} & {fmt_vn(r['precision'])} & {fmt_vn(r['recall'])} & {fmt_vn(r['f1-score'])} & {sup_s} \\\\"
        )
    lines.append(r"\midrule")
    mac = cr["macro avg"]
    wgt = cr["weighted avg"]
    lines.append(
        f"\\textbf{{Macro Avg}} & \\textbf{{{fmt_vn(mac['precision'])}}} & \\textbf{{{fmt_vn(mac['recall'])}}} & \\textbf{{{fmt_vn(mac['f1-score'])}}} & \\textbf{{1.656}} \\\\"
    )
    lines.append(
        f"Weighted Avg & {fmt_vn(wgt['precision'])} & {fmt_vn(wgt['recall'])} & {fmt_vn(wgt['f1-score'])} & 1.656 \\\\"
    )
    lines.append(r"\midrule")
    lines.append(
        f"\\multicolumn{{5}}{{l}}{{\\textbf{{Tổng thể Test:}} Acc = \\textbf{{{fmt_vn(tm['accuracy'])}}} \\;|\\; Macro-F1 = \\textbf{{{fmt_vn(tm['macro_f1'])}}} \\;|\\; QWK = \\textbf{{{fmt_vn(tm['qwk'])}}} \\;|\\; $\\text{{MAE}}_{{\\text{{KL}}}}$ = \\textbf{{{fmt_vn(tm['mae_kl'])}}}}} \\\\"
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    out = TABLES / "test_classification_report.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[TABLE] {out.relative_to(REPO)}")


def generate_error_analysis() -> dict:
    preds = pd.read_csv(RESULTS / "test_predictions.csv", dtype={"image_id": str})
    manifest = pd.read_csv(REPO / "data/metadata/manifest.csv", dtype={"image_id": str})
    roi = pd.read_csv(REPO / "roi.csv")
    roi["image_id"] = roi["file"].map(lambda s: Path(s).stem)

    df = preds.merge(manifest[["image_id", "relative_path", "patient_id"]], on="image_id", how="left")
    df = df.merge(roi[["image_id", "x", "y", "w", "h", "phuong_phap"]], on="image_id", how="left")

    errs = df[~df["is_correct"]].copy()
    n_total = len(df)
    n_err = len(errs)
    n_adj = int((errs["absolute_error"] == 1).sum())
    n_err2 = int((errs["absolute_error"] == 2).sum())
    n_err3 = int((errs["absolute_error"] == 3).sum())
    n_err4 = int((errs["absolute_error"] == 4).sum())
    n_under = int((errs["y_pred"] < errs["y_true"]).sum())
    n_over = int((errs["y_pred"] > errs["y_true"]).sum())

    # Pick 6 diverse, representative real misclassified test images:
    # 3 adjacent errors (|err|=1) across different classes + 3 severe multi-grade errors (|err|>=2)
    selected_rows = []
    used_patients = set()

    def pick_one(cond):
        sub = errs[cond & (~errs["patient_id"].isin(used_patients))].sort_values("image_id")
        if len(sub) == 0:
            sub = errs[cond].sort_values("image_id")
        if len(sub) > 0:
            row = sub.iloc[0]
            selected_rows.append(row)
            used_patients.add(row["patient_id"])
            return True
        return False

    # 3 adjacent cases: (1->0), (2->1 or 1->2), (4->3 or 3->2)
    pick_one((errs["y_true"] == 1) & (errs["y_pred"] == 0))
    pick_one((errs["y_true"] == 2) & (errs["y_pred"] == 1)) or pick_one((errs["y_true"] == 1) & (errs["y_pred"] == 2))
    pick_one((errs["y_true"] == 4) & (errs["y_pred"] == 3)) or pick_one((errs["y_true"] == 3) & (errs["y_pred"] == 2))

    # 3 multi-grade cases: highest |err| first, diverse true classes
    pick_one((errs["y_true"] == 4) & (errs["absolute_error"] >= 2))
    pick_one((errs["y_true"] == 3) & (errs["absolute_error"] >= 2))
    pick_one((errs["y_true"] == 0) & (errs["absolute_error"] >= 2)) or pick_one((errs["y_true"] == 2) & (errs["absolute_error"] >= 2))

    # Fill up to 6 if any condition had 0 matches
    if len(selected_rows) < 6:
        used_ids = {r["image_id"] for r in selected_rows}
        rem = errs[~errs["image_id"].isin(used_ids)].sort_values(["absolute_error", "image_id"], ascending=[False, True])
        for _, r in rem.iterrows():
            selected_rows.append(r)
            if len(selected_rows) >= 6:
                break

    # Plot 6 cases in a crisp 3x2 grid where each case shows [A | B | C+ROI] side by side
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 8.6))
    case_details = []
    for idx, (ax, row) in enumerate(zip(axes.ravel(), selected_rows)):
        fname = f"{row['image_id']}.png"
        im_a = cv2.imread(str(REPO / "xu_ly_anh/A" / fname), cv2.IMREAD_GRAYSCALE)
        im_b = cv2.imread(str(REPO / "xu_ly_anh/B" / fname), cv2.IMREAD_GRAYSCALE)
        im_c = cv2.imread(str(REPO / "xu_ly_anh/C" / fname), cv2.IMREAD_GRAYSCALE)

        im_c_bgr = cv2.cvtColor(im_c, cv2.COLOR_GRAY2RGB)
        x, y, w, h = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
        cv2.rectangle(im_c_bgr, (x, y), (x + w, y + h), (34, 197, 94), 2)

        sep = np.full((224, 4, 3), 255, dtype=np.uint8)
        strip = np.hstack([
            cv2.cvtColor(im_a, cv2.COLOR_GRAY2RGB),
            sep,
            cv2.cvtColor(im_b, cv2.COLOR_GRAY2RGB),
            sep,
            im_c_bgr,
        ])
        ax.imshow(strip)
        err_val = int(row["absolute_error"])
        kind = "Lệch liền kề" if err_val == 1 else f"Lệch {err_val} bậc"
        ttl_col = "#B45309" if err_val == 1 else "#991B1B"
        ax.set_title(
            f"Ca {idx+1}: {row['image_id']} | Thật: KL-{int(row['y_true'])} → Dự đoán: KL-{int(row['y_pred'])} ({kind})\n"
            f"[Trái→Phải: A (Gốc, std={im_a.std():.1f}) | B (CLAHE) | C+ROI ({row['phuong_phap']})]",
            fontsize=8.6,
            fontweight="bold",
            color=ttl_col,
            pad=5,
        )
        ax.axis("off")

        case_details.append({
            "case": idx + 1,
            "image_id": str(row["image_id"]),
            "patient_id": str(row["patient_id"]),
            "y_true": int(row["y_true"]),
            "y_pred": int(row["y_pred"]),
            "abs_error": err_val,
            "raw_mean": round(float(im_a.mean()), 2),
            "raw_std": round(float(im_a.std()), 2),
            "clahe_std": round(float(im_b.std()), 2),
            "roi": [x, y, w, h],
            "roi_method": str(row["phuong_phap"]),
        })

    fig.tight_layout(pad=1.0)
    out_fig = FIGS / "results/error_analysis_6_cases.png"
    fig.savefig(out_fig, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[FIG] {out_fig.relative_to(REPO)}")

    summary = {
        "n_test": n_total,
        "n_correct": n_total - n_err,
        "n_errors": n_err,
        "error_rate_pct": round(100.0 * n_err / n_total, 2),
        "err_eq_1": n_adj,
        "err_eq_1_pct_of_errors": round(100.0 * n_adj / max(n_err, 1), 2),
        "err_eq_2": n_err2,
        "err_eq_3": n_err3,
        "err_eq_4": n_err4,
        "err_ge_2": n_err2 + n_err3 + n_err4,
        "err_ge_2_pct_of_errors": round(100.0 * (n_err2 + n_err3 + n_err4) / max(n_err, 1), 2),
        "under_grading": n_under,
        "over_grading": n_over,
        "cases": case_details,
    }
    (LATEX / "tables/error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    copy_ml_figures()
    ts = generate_validation_table()
    generate_test_report_table(ts)
    generate_error_analysis()
