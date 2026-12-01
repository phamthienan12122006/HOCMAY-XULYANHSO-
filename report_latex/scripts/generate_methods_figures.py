#!/usr/bin/env python3
"""Generate real-image scientific illustrations for Chapter 3 (Methods)
and Chapter 4 (Experiments) from the verified project images and outputs.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "report_latex" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})


def make_preprocessing_comparison() -> None:
    """Real low-contrast X-ray (9048979R, KL-0, std=8.57): A, Global HE, B (CLAHE), C (CLAHE+Bilateral)."""
    p = REPO / "data/raw/KL_0/9048979R.png"
    img_a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    img_he = cv2.equalizeHist(img_a)
    img_b = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img_a)
    img_c = cv2.bilateralFilter(img_b, d=7, sigmaColor=50, sigmaSpace=50)

    imgs = [img_a, img_he, img_b, img_c]
    titles = [
        f"(1) Nhánh A: Ảnh gốc\n(mean={img_a.mean():.1f}, std={img_a.std():.1f})",
        f"(2) HE toàn cục (đối chiếu)\n(mean={img_he.mean():.1f}, std={img_he.std():.1f})",
        f"(3) Nhánh B: CLAHE\n(mean={img_b.mean():.1f}, std={img_b.std():.1f})",
        f"(4) Nhánh C: CLAHE+Bilateral\n(mean={img_c.mean():.1f}, std={img_c.std():.1f})",
    ]
    colors = ["#1D5B9B", "#64748B", "#0B3C6D", "#0F766E"]

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.4), gridspec_kw={"height_ratios": [1.85, 1.0]})
    for i, (im, ttl, col) in enumerate(zip(imgs, titles, colors)):
        axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(ttl, fontsize=9.5, fontweight="bold", color="#0B3C6D", pad=6)
        axes[0, i].axis("off")

        hist, bins = np.histogram(im.ravel(), bins=64, range=(0, 256))
        axes[1, i].fill_between(bins[:-1], hist, color=col, alpha=0.35)
        axes[1, i].plot(bins[:-1], hist, color=col, linewidth=1.2)
        axes[1, i].set_xlim(0, 255)
        axes[1, i].set_xlabel("Mức xám [0–255]", fontsize=8.5)
        if i == 0:
            axes[1, i].set_ylabel("Số điểm ảnh", fontsize=8.5)
        axes[1, i].tick_params(labelsize=7.8)
        axes[1, i].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(pad=1.0)
    out = FIG_DIR / "preprocessing" / "preprocessing_abc_comparison.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {out}")


def make_fourier_demo() -> None:
    """Exploratory 2D DFT magnitude spectrum + GLPF (D0=30) illustration on real X-ray 9003175L."""
    p = REPO / "data/raw/KL_0/9003175L.png"
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    H, W = img.shape
    f_shift = np.fft.fftshift(np.fft.fft2(img))
    mag = np.log1p(np.abs(f_shift))

    u = np.arange(H) - H / 2.0
    v = np.arange(W) - W / 2.0
    V, U = np.meshgrid(v, u)
    D2 = U**2 + V**2
    D0 = 30.0
    H_glpf = np.exp(-D2 / (2.0 * D0**2))

    f_filt = f_shift * H_glpf
    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(f_filt)))
    img_back = np.clip(img_back, 0, 255)

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.2))
    panels = [
        (img, "(a) Ảnh gốc (9003175L)", "gray"),
        (mag, "(b) Phổ biên độ log |F(u,v)|", "inferno"),
        (H_glpf, "(c) Bộ lọc GLPF ($D_0 = 30$)", "viridis"),
        (img_back, "(d) Ảnh sau lọc thông thấp", "gray"),
    ]
    for ax, (arr, ttl, cm) in zip(axes, panels):
        ax.imshow(arr, cmap=cm)
        ax.set_title(ttl, fontsize=9.5, fontweight="bold", color="#0B3C6D", pad=6)
        ax.axis("off")

    fig.tight_layout(pad=0.9)
    out = FIG_DIR / "preprocessing" / "fourier_glpf_demo.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {out}")


def _compute_roi_detail(img_b: np.ndarray):
    H, W = img_b.shape
    x0, x1 = int(W * 0.25), int(W * 0.75)
    raw_prof = img_b[:, x0:x1].astype(np.float32).mean(axis=1)
    prof = cv2.GaussianBlur(raw_prof[:, None], (1, 15), 0).ravel()
    lo, hi = int(H * 0.30), int(H * 0.70)
    seg = prof[lo:hi]
    cy = lo + int(np.argmin(seg))
    delta = float(seg.max() - seg.min())
    ok = delta > 8.0
    method = "profile" if ok else "fallback_giua"
    if not ok:
        cy = H // 2
    rw, rh = int(W * 0.70), int(H * 0.35)
    x = max(0, (W - rw) // 2)
    y = int(np.clip(cy - rh // 2, 0, H - rh))
    return raw_prof, prof, lo, hi, cy, delta, (x, y, rw, rh, method)


def make_roi_profile_demo() -> None:
    """Visualize Khiem's vertical intensity profile ROI on normal success vs the 1 fallback image."""
    cases = [
        (REPO / "data/raw/KL_0/9003175L.png", "9003175L (KL-0, profile)"),
        (REPO / "data/raw/KL_4/9671958L.png", "9671958L (KL-4, fallback_giua)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.6), gridspec_kw={"width_ratios": [1.0, 1.15, 1.0, 1.15]})

    labels_img = ["(a)", "(c)"]
    labels_prf = ["(b)", "(d)"]

    for idx, (path, name) in enumerate(cases):
        g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        b = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        raw_p, sm_p, lo, hi, cy, delta, (x, y, rw, rh, method) = _compute_roi_detail(b)

        ax_im = axes[2 * idx]
        ax_pr = axes[2 * idx + 1]

        ax_im.imshow(b, cmap="gray", vmin=0, vmax=255)
        color_box = "#16A34A" if method == "profile" else "#DC2626"
        rect = plt.Rectangle((x, y), rw, rh, edgecolor=color_box, facecolor="none", linewidth=2.0)
        ax_im.add_patch(rect)
        ax_im.axhline(cy, color="#F59E0B", linestyle="--", linewidth=1.2)
        ax_im.set_title(f"{labels_img[idx]} {name}", fontsize=9.2, fontweight="bold", color="#0B3C6D", pad=5)
        ax_im.axis("off")

        ys = np.arange(len(sm_p))
        ax_pr.axhspan(lo, hi, color="#DBEAFE", alpha=0.65, label="Vùng tìm [30%–70% H]")
        ax_pr.plot(raw_p, ys, color="#94A3B8", linewidth=0.8, alpha=0.8, label="Profile thô")
        ax_pr.plot(sm_p, ys, color="#0B3C6D", linewidth=1.7, label="Profile mịn (Gauss)")
        ax_pr.axhline(cy, color="#DC2626" if method != "profile" else "#16A34A", linestyle="--", linewidth=1.3, label=f"$c_y={cy}$")
        ax_pr.invert_yaxis()
        ax_pr.set_ylim(224, 0)
        ax_pr.set_xlabel("Cường độ trung bình", fontsize=8.5)
        ax_pr.set_ylabel("Tọa độ hàng y (pixel)", fontsize=8.5)
        ax_pr.set_title(f"{labels_prf[idx]} Hồ sơ sáng ($\\Delta={delta:.1f}$)", fontsize=9.2, fontweight="bold", color="#0B3C6D", pad=5)
        ax_pr.tick_params(labelsize=7.8)
        ax_pr.legend(loc="lower left", fontsize=7.0, framealpha=0.85)
        ax_pr.grid(alpha=0.3, linestyle="--")

    fig.tight_layout(pad=0.9)
    out = FIG_DIR / "roi" / "roi_profile_demo.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {out}")


def make_hog_demo() -> None:
    """Real HOG visualization (128x128, 9 orientations, 16x16 cell) on KL-0 vs KL-4 (Branch B)."""
    cases = [
        (REPO / "data/raw/KL_0/9003175L.png", "KL-0: 9003175L"),
        (REPO / "data/raw/KL_4/9003430L.png", "KL-4"),
    ]
    # Find an actual KL-4 file dynamically so we never guess filenames
    kl4_files = sorted((REPO / "data/raw/KL_4").glob("*.png"))
    cases[1] = (kl4_files[0], f"KL-4: {kl4_files[0].stem}")

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.2))
    for i, (path, label) in enumerate(cases):
        g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        b = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        arr128 = np.asarray(Image.fromarray(b, mode="L").resize((128, 128), Image.Resampling.BILINEAR))
        _, hog_im = hog(
            arr128,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True,
        )
        axes[2 * i].imshow(arr128, cmap="gray", vmin=0, vmax=255)
        axes[2 * i].set_title(f"Ảnh CLAHE 128×128\n({label})", fontsize=9.2, fontweight="bold", color="#0B3C6D")
        axes[2 * i].axis("off")

        axes[2 * i + 1].imshow(hog_im, cmap="magma")
        axes[2 * i + 1].set_title(f"Biểu đồ hướng HOG\n({label})", fontsize=9.2, fontweight="bold", color="#0B3C6D")
        axes[2 * i + 1].axis("off")

    fig.tight_layout(pad=0.9)
    out = FIG_DIR / "preprocessing" / "hog_visualization_demo.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {out}")


if __name__ == "__main__":
    make_preprocessing_comparison()
    make_fourier_demo()
    make_roi_profile_demo()
    make_hog_demo()
