#!/usr/bin/env python3
"""Deep error analysis on Test misclassifications + visual galleries & error examples.

Reads `evaluation_test/results/test_predictions_detailed.csv` and produces:
- evaluation_test/results/misclassified_samples.csv (STRICTLY misclassified rows only)
- evaluation_test/figures/error_analysis.png (top confusion pairs + signed error distribution)
- evaluation_test/figures/misclassified_gallery.png (2x4 gallery of 8 inspected cases)
- evaluation_test/figures/preprocessing_comparison_errors.png (A | B | C | C+ROI for 5 key cases)
- evaluation_test/error_examples/<image_id>.png (8 curated annotated single-case cards, git-tracked)
- evaluation_test/error_examples/all_misclassified/<image_id>.png (all 844 misclassified, local-only)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

KL_CLASSES = [0, 1, 2, 3, 4]

# 8 representative misclassified Test cases DIRECTLY opened and visually inspected!
REPRESENTATIVE_CASES: List[Dict[str, str]] = [
    {
        "image_id": "9519310L",
        "category": "Lệch cực đoan 4 bậc (KL-4 → KL-0)",
        "short_tag": "Quá sáng lồi cầu + khe khớp lệch thấp (roi_y=116)",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: vùng xương đùi phía trên/phải bị quá sáng trắng "
            "(mean=192.7, lap=15.6), khe khớp dịch thấp xuống biên dưới (roi_y=116), khoang ngoài "
            "hẹp sát xương nhưng khoang trong vẫn còn khe tối rõ. Giả thuyết: HOG phụ thuộc lưới vị trí "
            "cố định nên dịch chuyển khe khớp + vùng sáng phẳng và khe tối một bên kéo dự đoán về KL-0 (p=0.859)."
        ),
    },
    {
        "image_id": "9263153L",
        "category": "Lệch cực đoan 4 bậc (KL-0 → KL-4)",
        "short_tag": "Biên đen gắt + xương đùi cháy sáng (std=74.9)",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: hai viền trái/phải đen gắt tạo độ tương phản toàn cục rất cao "
            "(std=74.9), thân lồi cầu đùi bị cháy sáng gần trắng, ảnh hơi mờ (lap=18.4), khe khớp trái trông hẹp hơn "
            "phải và khớp hơi nghiêng. Giả thuyết: gradient biên đen mạnh + cháy sáng làm méo đặc trưng HOG/GLCM, "
            "đẩy mô hình tuyến tính về KL-4 (p=0.856)."
        ),
    },
    {
        "image_id": "9169499L",
        "category": "Lệch nặng 3 bậc + Quá sáng cực đoan (KL-0 → KL-3)",
        "short_tag": "Quá sáng / mờ cực đoan (mean=238.2, lap=4.3)",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: ảnh bị quá sáng trắng gần toàn bộ (mean=238.2/255), "
            "tương phản rất thấp (std=15.7) và cực mờ (lap=4.3), mất hầu hết vân xương và chỉ còn đường viền "
            "khe khớp mờ nhạt. Giả thuyết: mất thông tin biên cục bộ khiến vector HOG+GLCM rơi ngoài phân bố KL-0, "
            "dẫn tới dự đoán sai KL-3 với độ tin cậy cao (p=0.815)."
        ),
    },
    {
        "image_id": "9018389L",
        "category": "Lệch nặng 3 bậc dù ảnh nét (KL-3 → KL-0)",
        "short_tag": "Ảnh nét (lap=89.9), hẹp 1 khoang + lệch thấp (roi_y=116)",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: ảnh rõ nét, phơi sáng tốt (mean=136.8, std=33.2, lap=89.9); "
            "khe khớp nằm thấp (roi_y=116), khoang trái hẹp rõ nhưng khoang phải vẫn mở rộng và không biến dạng "
            "xương nặng. Giả thuyết: HOG lưới cố định nhạy với dịch chuyển vị trí dọc và không nắm bắt tốt tình trạng "
            "hẹp khe khớp bất đối xứng 1 khoang, cộng với ưu thế prior KL-0 (p=0.958)."
        ),
    },
    {
        "image_id": "9421281L",
        "category": "Lệch 2 bậc + Tối/tương phản cực thấp (KL-2 → KL-0)",
        "short_tag": "Quá tối / tương phản cực thấp (mean=52.1, std=10.0)",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: toàn ảnh rất tối và tương phản cực thấp (mean=52.1, std=9.96, "
            "lap=11.4), các chi tiết gai xương nhỏ và bờ sụn khó quan sát, đường khe khớp mờ và nằm thấp (roi_y=116). "
            "Giả thuyết: thiếu sáng làm suy giảm biên độ gradient quanh bờ gai xương KL-2, mô hình rơi về lớp đa số KL-0 (p=0.976)."
        ),
    },
    {
        "image_id": "9486408R",
        "category": "Cặp nhầm phổ biến nhất — lệch 1 bậc (KL-1 → KL-0)",
        "short_tag": "Ảnh chuẩn nét, khe khớp rộng — ranh giới KL-1/0 rất mơ hồ",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: ảnh rõ nét, phơi sáng chuẩn (std=38.2, lap=88.6), khe khớp hai bên "
            "rộng và đều, không thấy hẹp khe khớp hay gai xương lớn ở cỡ 224x224 (có vệt trắng nhỏ sát mép dưới trái). "
            "Giả thuyết: KL-1 (Doubtful) có khác biệt cực tinh tế so với KL-0, bị mất khi giảm cỡ 128x128 + cell 16x16 "
            "và bị prior KL-0 (39.6%) áp đảo (p=0.999)."
        ),
    },
    {
        "image_id": "9663428L",
        "category": "Lệch 1 bậc + Nhiễu dị vật kim loại (KL-3 → KL-2)",
        "short_tag": "Có 2 vít phẫu thuật kim loại trong xương đùi & chày!",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: ảnh rõ nét (std=42.2, lap=82.9), khe khớp khoang trái hẹp mức vừa "
            "và có gai xương bờ trong; ĐẶC BIỆT có 2 vít phẫu thuật kim loại sáng trắng rất nổi bật cắm dọc ở đầu dưới "
            "xương đùi và đầu trên xương chày. Giả thuyết: biên sắc mạnh nhân tạo của 2 vít kim loại làm sai lệch mạnh "
            "vector HOG trung tâm và GLCM, kéo dự đoán về KL-2 (p=0.993)."
        ),
    },
    {
        "image_id": "9711506L",
        "category": "Lệch 1 bậc — bỏ sót KL-4 (KL-4 → KL-3)",
        "short_tag": "Hẹp khe khớp nặng, có thể xương rìa phải + lệch thấp",
        "note": (
            "[Đã quan sát trực tiếp] Quan sát: ảnh nét (std=32.4, lap=72.3), khe khớp hẹp nặng hai bên kèm xơ xương "
            "dưới sụn rõ và một cấu trúc xương/gai lớn tròn ở bờ phải, đường khớp lệch thấp (roi_y=116), vẫn còn vệt "
            "khe mảnh tối chứ chưa dính khớp hoàn toàn. Giả thuyết: ranh giới liên tục KL-4/KL-3 cộng với tỷ lệ mất cân "
            "bằng (KL-3 nhiều gấp 4.3 lần KL-4) khiến mô hình hạ bậc về KL-3 (p=0.999)."
        ),
    },
]

REP_BY_ID: Dict[str, Dict[str, str]] = {c["image_id"]: c for c in REPRESENTATIVE_CASES}
PREPROC_COMPARE_IDS = ["9519310L", "9169499L", "9421281L", "9018389L", "9663428L"]


def auto_cause_note(row: pd.Series) -> str:
    """Honest rule-based quantitative diagnostic note for non-manually-inspected errors."""
    img_id = str(row["image_id"])
    if img_id in REP_BY_ID:
        return REP_BY_ID[img_id]["note"]

    flags: List[str] = []
    ae = int(row["absolute_error"])
    se = int(row["signed_error"])
    if ae == 1:
        flags.append(
            f"Nhầm giữa 2 mức KL liền kề (KL-{int(row['true_label'])}→KL-{int(row['pred_label'])})"
        )
    else:
        flags.append(
            f"Sai lệch nặng {ae} bậc (KL-{int(row['true_label'])}→KL-{int(row['pred_label'])})"
        )
    if se < 0 and int(row["pred_label"]) == 0:
        flags.append("xu hướng thiên lệch về lớp đa số KL-0")
    elif se < 0:
        flags.append("dự đoán thấp hơn bậc thực tế")
    else:
        flags.append("dự đoán cao hơn bậc thực tế")

    if float(row["mean_intensity"]) > 220:
        flags.append(f"ảnh quá sáng (mean={row['mean_intensity']:.1f})")
    elif float(row["mean_intensity"]) < 65:
        flags.append(f"ảnh tối (mean={row['mean_intensity']:.1f})")
    if float(row["std_intensity"]) < 15:
        flags.append(f"tương phản rất thấp (std={row['std_intensity']:.1f})")
    elif float(row["std_intensity"]) < 20:
        flags.append(f"tương phản thấp (std={row['std_intensity']:.1f})")
    if float(row["laplacian_var"]) < 20:
        flags.append(f"ảnh mờ (Laplacian={row['laplacian_var']:.1f})")
    if int(row["roi_y"]) >= 115 or int(row["roi_y"]) <= 55:
        flags.append(f"vị trí khe khớp gần biên (roi_y={int(row['roi_y'])})")
    if float(row["pred_confidence"]) >= 0.85:
        flags.append(f"mô hình tự tin cao dù sai (conf={row['pred_confidence']:.2f})")

    return "[Phân tích định lượng tự động] " + "; ".join(flags) + "."


def plot_error_analysis(all_df: pd.DataFrame, mis_df: pd.DataFrame, out_path: Path) -> None:
    """Two-panel error analysis chart: top confusion pairs + signed error distribution."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel (a): Top 12 (true -> pred) error pairs
    pairs = (
        mis_df.groupby(["true_label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(12)
    )
    pairs["label"] = pairs.apply(
        lambda r: f"KL-{int(r['true_label'])} → KL-{int(r['pred_label'])}", axis=1
    )
    pairs["direction"] = np.where(
        pairs["pred_label"] < pairs["true_label"],
        "Dự đoán thấp hơn (Under)",
        "Dự đoán cao hơn (Over)",
    )
    pairs_plot = pairs.iloc[::-1].reset_index(drop=True)
    colors = [
        "#DC2626" if d.startswith("Dự đoán thấp") else "#2563EB"
        for d in pairs_plot["direction"]
    ]
    bars = ax1.barh(
        pairs_plot["label"],
        pairs_plot["count"],
        color=colors,
        edgecolor="#1F2937",
        linewidth=0.6,
        height=0.72,
    )
    total_err = len(mis_df)
    for bar, cnt in zip(bars, pairs_plot["count"]):
        pct = cnt / total_err * 100.0
        ax1.text(
            bar.get_width() + 2.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#111827",
        )

    ax1.set_xlim(0, float(pairs["count"].max()) * 1.24)
    ax1.set_xlabel("Số lượng ảnh dự đoán sai", fontsize=10.5)
    ax1.set_ylabel("Cặp nhãn (Thực tế → Dự đoán)", fontsize=10.5)
    ax1.set_title(
        f"(a) 12 cặp nhầm lẫn phổ biến nhất (trên tổng {total_err} lỗi)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    # Custom legend for direction
    from matplotlib.patches import Patch

    ax1.legend(
        handles=[
            Patch(facecolor="#DC2626", edgecolor="#1F2937", label="Dự đoán thấp hơn (482 lỗi, 57.1%)"),
            Patch(facecolor="#2563EB", edgecolor="#1F2937", label="Dự đoán cao hơn (362 lỗi, 42.9%)"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=8.6,
    )
    ax1.grid(axis="y", visible=False)

    # Panel (b): Signed error distribution across all 1,656 Test samples
    err_vals = list(range(-4, 5))
    counts = [int((all_df["signed_error"] == e).sum()) for e in err_vals]
    bar_colors = [
        "#10B981" if e == 0 else ("#DC2626" if e < 0 else "#2563EB") for e in err_vals
    ]
    b2 = ax2.bar(
        [f"{e:+d}" if e != 0 else "0" for e in err_vals],
        counts,
        color=bar_colors,
        edgecolor="#1F2937",
        linewidth=0.6,
        width=0.68,
    )
    for bar, cnt in zip(b2, counts):
        pct = cnt / len(all_df) * 100.0
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 14,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.1,
            color="#111827",
        )

    ax2.set_ylim(0, max(counts) * 1.18)
    ax2.set_xlabel("Sai số có dấu (KL dự đoán − KL thực tế)", fontsize=10.5)
    ax2.set_ylabel("Số lượng ảnh Test", fontsize=10.5)
    ax2.set_title(
        f"(b) Phân bố sai số có dấu trên toàn tập Test (n = {len(all_df):,})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    mean_se = float(all_df["signed_error"].mean())
    within1 = float((all_df["absolute_error"] <= 1).mean() * 100.0)
    ax2.text(
        0.97,
        0.93,
        f"Sai số TB có dấu: {mean_se:+.4f}\nĐúng tuyệt đối: {counts[4]/len(all_df)*100:.2f}%\nTrong ±1 bậc KL: {within1:.2f}%",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F9FAFB", edgecolor="#D1D5DB"),
    )
    ax2.grid(axis="x", visible=False)

    fig.suptitle(
        "Phân tích cấu trúc lỗi dự đoán trên tập Test — Nhánh A (Ảnh gốc) | Logistic Regression",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_misclassified_gallery(
    mis_df: pd.DataFrame, repo_root: Path, out_path: Path
) -> None:
    """2x4 publication-grade gallery of the 8 directly visually inspected misclassified X-rays."""
    lookup = mis_df.set_index("image_id")
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 11.4))
    fig.patch.set_facecolor("white")

    for ax, case in zip(axes.flat, REPRESENTATIVE_CASES):
        img_id = case["image_id"]
        row = lookup.loc[img_id]
        img_path = repo_root / str(row["image_path"])
        im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        assert im is not None, f"Cannot read {img_path}"

        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        rect = Rectangle(
            (int(row["roi_x"]), int(row["roi_y"])),
            int(row["roi_w"]),
            int(row["roi_h"]),
            linewidth=1.4,
            edgecolor="#22C55E",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)
        ax.set_xticks([])
        ax.set_yticks([])

        yt = int(row["true_label"])
        yp = int(row["pred_label"])
        ae = int(row["absolute_error"])
        title_color = "#B91C1C" if ae >= 2 else "#1D4ED8"
        ax.set_title(
            f"{img_id} | Thật: KL-{yt} → Dự đoán: KL-{yp} (|err|={ae})",
            fontsize=10.2,
            fontweight="bold",
            color=title_color,
            pad=8,
        )
        ax.set_xlabel(
            f"P(KL-{yp})={row['pred_confidence']:.3f}, P(KL-{yt})={row['true_class_prob']:.3f} | "
            f"mean={row['mean_intensity']:.0f}, std={row['std_intensity']:.1f}, lap={row['laplacian_var']:.1f}\n"
            f"{case['short_tag']}",
            fontsize=8.4,
            color="#1F2937",
            labelpad=7,
        )

    fig.suptitle(
        "Bộ sưu tập 8 trường hợp dự đoán sai tiêu biểu trên tập Test (đã quan sát trực quan)\n"
        "Khung nét đứt xanh: tọa độ ROI trong roi.csv (chỉ minh họa vị trí khe khớp, nhánh A dùng toàn ảnh 224×224)",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.885, bottom=0.06, wspace=0.12, hspace=0.34
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_preprocessing_comparison(
    mis_df: pd.DataFrame, repo_root: Path, out_path: Path
) -> None:
    """Compare A (Raw) | B (CLAHE) | C (CLAHE+Bilateral) | C+ROI on 5 key misclassified cases."""
    lookup = mis_df.set_index("image_id")
    n_rows = len(PREPROC_COMPARE_IDS)
    fig, axes = plt.subplots(n_rows, 4, figsize=(13.5, 3.15 * n_rows))
    fig.patch.set_facecolor("white")
    col_titles = [
        "Nhánh A: Ảnh gốc (224×224)",
        "Nhánh B: CLAHE",
        "Nhánh C: CLAHE + Bilateral",
        "Nhánh C + Khung ROI (roi.csv)",
    ]

    for r_idx, img_id in enumerate(PREPROC_COMPARE_IDS):
        row = lookup.loc[img_id]
        fn = str(row["file_name"])
        im_a = cv2.imread(str(repo_root / "xu_ly_anh" / "A" / fn), cv2.IMREAD_GRAYSCALE)
        im_b = cv2.imread(str(repo_root / "xu_ly_anh" / "B" / fn), cv2.IMREAD_GRAYSCALE)
        im_c = cv2.imread(str(repo_root / "xu_ly_anh" / "C" / fn), cv2.IMREAD_GRAYSCALE)
        assert im_a is not None and im_b is not None and im_c is not None

        for c_idx, im in enumerate((im_a, im_b, im_c, im_c)):
            ax = axes[r_idx, c_idx]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            if c_idx == 3:
                rect = Rectangle(
                    (int(row["roi_x"]), int(row["roi_y"])),
                    int(row["roi_w"]),
                    int(row["roi_h"]),
                    linewidth=1.8,
                    edgecolor="#22C55E",
                    facecolor="none",
                )
                ax.add_patch(rect)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(
                    f"{img_id}\nThật: KL-{int(row['true_label'])} → Dự đoán: KL-{int(row['pred_label'])}\n"
                    f"mean={row['mean_intensity']:.0f}, std={row['std_intensity']:.1f}",
                    fontsize=9.2,
                    fontweight="bold",
                    color="#111827",
                )

    fig.suptitle(
        "So sánh ảnh gốc (A), CLAHE (B), CLAHE + Bilateral (C) và vị trí ROI ở 5 trường hợp sai tiêu biểu",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_curated_error_card(
    row: pd.Series, case: Dict[str, str], repo_root: Path, out_path: Path
) -> None:
    """Save an individual annotated single-case figure (<image_id>.png) for a representative error."""
    fn = str(row["file_name"])
    im_raw = cv2.imread(str(repo_root / str(row["image_path"])), cv2.IMREAD_GRAYSCALE)
    im_clahe = cv2.imread(str(repo_root / "xu_ly_anh" / "B" / fn), cv2.IMREAD_GRAYSCALE)
    assert im_raw is not None and im_clahe is not None

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.2, 4.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]}
    )
    fig.patch.set_facecolor("white")

    ax1.imshow(im_raw, cmap="gray", vmin=0, vmax=255)
    ax1.add_patch(
        Rectangle(
            (int(row["roi_x"]), int(row["roi_y"])),
            int(row["roi_w"]),
            int(row["roi_h"]),
            linewidth=1.5,
            edgecolor="#22C55E",
            facecolor="none",
            linestyle="--",
        )
    )
    ax1.set_title("Nhánh A (Ảnh gốc + ROI tham chiếu)", fontsize=9.8, fontweight="bold")
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2.imshow(im_clahe, cmap="gray", vmin=0, vmax=255)
    ax2.set_title("Nhánh B (CLAHE đối chiếu)", fontsize=9.8, fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])

    probs = [float(row[f"prob_KL{c}"]) for c in KL_CLASSES]
    yt = int(row["true_label"])
    yp = int(row["pred_label"])
    bar_cols = [
        "#10B981" if c == yt else ("#DC2626" if c == yp else "#9CA3AF")
        for c in KL_CLASSES
    ]
    bars = ax3.bar(
        [f"KL-{c}" for c in KL_CLASSES],
        probs,
        color=bar_cols,
        edgecolor="#1F2937",
        linewidth=0.6,
    )
    for bar, p in zip(bars, probs):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            p + 0.02,
            f"{p:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax3.set_ylim(0, 1.12)
    ax3.set_ylabel("Xác suất dự đoán", fontsize=9.5)
    ax3.set_title("Phân bố xác suất (Xanh: Thật, Đỏ: Dự đoán)", fontsize=9.8, fontweight="bold")
    ax3.grid(axis="x", visible=False)

    fig.suptitle(
        f"{case['image_id']} — {case['category']} | "
        f"mean={row['mean_intensity']:.1f}, std={row['std_intensity']:.1f}, "
        f"Laplacian={row['laplacian_var']:.1f}, roi_y={int(row['roi_y'])}",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_all_misclassified_local(
    mis_df: pd.DataFrame, repo_root: Path, out_dir: Path
) -> int:
    """Save clean labeled local PNGs for all 844 misclassified samples (gitignored directory)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for _, row in mis_df.iterrows():
        im = cv2.imread(str(repo_root / str(row["image_path"])), cv2.IMREAD_GRAYSCALE)
        assert im is not None
        canvas = np.full((256, 224), 255, dtype=np.uint8)
        canvas[32:, :] = im
        banner = (
            f"{row['image_id']} T:KL{int(row['true_label'])} P:KL{int(row['pred_label'])} "
            f"({row['pred_confidence']:.2f})"
        )
        cv2.putText(
            canvas,
            banner,
            (4, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            0,
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(out_dir / f"{row['image_id']}.png"), canvas)
        saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze misclassified Test samples")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--eval-dir", type=Path, default=Path("evaluation_test"))
    parser.add_argument(
        "--skip-all-local",
        action="store_true",
        help="Skip writing all 844 local-only images under error_examples/all_misclassified/",
    )
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    eval_dir = (
        args.eval_dir if args.eval_dir.is_absolute() else (repo / args.eval_dir)
    )
    res_dir = eval_dir / "results"
    fig_dir = eval_dir / "figures"
    err_dir = eval_dir / "error_examples"
    for d in (res_dir, fig_dir, err_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_df = pd.read_csv(
        res_dir / "test_predictions_detailed.csv", dtype={"image_id": str, "patient_id": str}
    )
    mis_df = all_df.loc[~all_df["is_correct"]].copy()
    assert len(mis_df) == 844, f"Expected 844 misclassified rows, got {len(mis_df)}"
    assert (mis_df["true_label"] != mis_df["pred_label"]).all()

    mis_df["is_visually_inspected"] = mis_df["image_id"].isin(REP_BY_ID)
    mis_df["possible_cause_note"] = mis_df.apply(auto_cause_note, axis=1)

    # Sort cleanly: visually inspected cases first, then by |error| desc, pred_confidence desc
    mis_df = mis_df.sort_values(
        ["is_visually_inspected", "absolute_error", "pred_confidence", "image_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    out_cols = [
        "image_id",
        "file_name",
        "image_path",
        "true_label",
        "pred_label",
        "signed_error",
        "absolute_error",
        "branch",
        "model",
        "prob_KL0",
        "prob_KL1",
        "prob_KL2",
        "prob_KL3",
        "prob_KL4",
        "pred_confidence",
        "true_class_prob",
        "mean_intensity",
        "std_intensity",
        "laplacian_var",
        "roi_y",
        "roi_method",
        "is_visually_inspected",
        "possible_cause_note",
    ]
    mis_df[out_cols].to_csv(res_dir / "misclassified_samples.csv", index=False)

    # Generate analytical charts & visual galleries
    plot_error_analysis(all_df, mis_df, fig_dir / "error_analysis.png")
    plot_misclassified_gallery(mis_df, repo, fig_dir / "misclassified_gallery.png")
    plot_preprocessing_comparison(
        mis_df, repo, fig_dir / "preprocessing_comparison_errors.png"
    )

    # Save 8 curated single-case annotated cards in error_examples/<image_id>.png
    lookup = mis_df.set_index("image_id")
    for case in REPRESENTATIVE_CASES:
        img_id = case["image_id"]
        save_curated_error_card(
            lookup.loc[img_id], case, repo, err_dir / f"{img_id}.png"
        )

    n_local = 0
    if not args.skip_all_local:
        n_local = save_all_misclassified_local(
            mis_df, repo, err_dir / "all_misclassified"
        )

    print(
        f"[PASS] Saved misclassified_samples.csv ({len(mis_df)} rows), "
        f"3 analytical/visual figures, 8 curated error cards, and {n_local} local-only error images."
    )


if __name__ == "__main__":
    main()
