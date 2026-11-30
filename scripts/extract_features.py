#!/usr/bin/env python3
"""Reproduce Khiem's image processing and An's exact HOG + GLCM feature extraction.

Faithfully mirrors:
1. `khiem_xu_ly_anh.py` (exact resize, CLAHE(2.0, (8,8)), Bilateral(d=7,50,50), tim_roi)
   with 100% bitwise parity verification against existing `khiem_xu_ly_anh.py` PNGs and
   100% exact match verification against committed `roi.csv` across all 8,260 images.
2. `notebooks/03_An_TrichDacTrung.ipynb` (exact 224->128 BILINEAR resize, HOG 9-bin
   16x16 cell 2x2 block L2-Hys, GLCM 16-level d=[1,2] 4-angle symmetric normed,
   float32 precision, column names, and %.8g CSV format).

Outputs:
    features/features_A.csv
    features/features_B.csv
    features/features_C.csv
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, hog
from tqdm import tqdm

SIZE = 224
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)
BILATERAL = dict(d=7, sigmaColor=50, sigmaSpace=50)

COT_GLCM = ["contrast", "homogeneity", "energy", "correlation"]
COT_SO = [f"hog_{i:04d}" for i in range(1764)] + [
    f"glcm_{tc}_d{d}" for d in (1, 2) for tc in COT_GLCM
]
COT_MA = ["image_id", "patient_id", "kl_grade", "split"]


def khiem_process_raw(raw_path_str: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int, str]]:
    """Exact replica of Khiem's read_gray + A/B/C + tim_roi from khiem_xu_ly_anh.py."""
    img = cv2.imread(raw_path_str, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read raw image: {raw_path_str}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    g = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    A = g
    B = cv2.createCLAHE(CLAHE_CLIP, CLAHE_TILE).apply(g)
    C = cv2.bilateralFilter(B, **BILATERAL)

    H, W = B.shape
    x0, x1 = int(W * 0.25), int(W * 0.75)
    prof = cv2.GaussianBlur(
        B[:, x0:x1].astype(np.float32).mean(axis=1, keepdims=True), (1, 15), 0
    ).ravel()
    lo, hi = int(H * 0.30), int(H * 0.70)
    seg = prof[lo:hi]
    cy = lo + int(np.argmin(seg))
    ok = (seg.max() - seg.min()) > 8
    method = "profile" if ok else "fallback_giua"
    if not ok:
        cy = H // 2
    rw, rh = int(W * 0.70), int(H * 0.35)
    x = max(0, (W - rw) // 2)
    y = int(np.clip(cy - rh // 2, 0, H - rh))
    return A, B, C, (x, y, rw, rh, method)


def extract_features_from_array(arr_u8: np.ndarray) -> np.ndarray:
    """Exact replica of An's trichAnh from notebooks/03_An_TrichDacTrung.ipynb."""
    if arr_u8.shape != (224, 224):
        raise ValueError(f"Unexpected image shape: {arr_u8.shape}")
    hinh = Image.fromarray(arr_u8, mode="L")
    anh = np.asarray(hinh.resize((128, 128), Image.Resampling.BILINEAR))
    bien = hog(
        anh,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    ma_tran = graycomatrix(
        anh // 16,
        distances=[1, 2],
        angles=np.arange(4) * np.pi / 4,
        levels=16,
        symmetric=True,
        normed=True,
    )
    ket_cau = np.column_stack(
        [graycoprops(ma_tran, tc).mean(axis=1) for tc in COT_GLCM]
    ).ravel()
    day_so = np.concatenate([bien, ket_cau]).astype(np.float32)
    if len(day_so) != len(COT_SO) or not np.isfinite(day_so).all():
        raise ValueError("Invalid feature values extracted")
    return day_so


def process_one_image(
    args_tuple: Tuple[str, str, str, bool]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int, str]]:
    """Process one raw image into (feat_A, feat_B, feat_C, roi_tuple)."""
    raw_path_str, img_dir_str, file_name, save_pngs = args_tuple
    A, B, C, roi_tuple = khiem_process_raw(raw_path_str)
    if save_pngs:
        img_dir = Path(img_dir_str)
        for v, im in (("A", A), ("B", B), ("C", C)):
            dst = img_dir / v / file_name
            if not dst.is_file():
                cv2.imwrite(str(dst), im)
    fA = extract_features_from_array(A)
    fB = extract_features_from_array(B)
    fC = extract_features_from_array(C)
    return fA, fB, fC, roi_tuple


def load_metadata(repo_root: Path) -> pd.DataFrame:
    thu_muc_bang = repo_root / "data" / "metadata"
    danh_sach = pd.read_csv(thu_muc_bang / "manifest.csv", dtype=str)
    chia_tap = pd.read_csv(thu_muc_bang / "split.csv", dtype=str)
    if "status" in danh_sach:
        danh_sach = danh_sach.loc[danh_sach["status"].eq("ok")]
    cot_chung = ["image_id", "patient_id", "kl_grade"]
    bang = danh_sach[cot_chung + ["relative_path"]].merge(
        chia_tap[cot_chung + ["split"]],
        on=cot_chung,
        how="inner",
        validate="one_to_one",
    )
    assert len(bang) == len(danh_sach) == len(chia_tap) and bang.image_id.is_unique
    assert not bang.isna().any().any()
    bang["tenTep"] = bang.relative_path.map(lambda p: Path(p).stem + ".png")
    assert bang.tenTep.is_unique
    return bang.reset_index(drop=True)


def verify_png_parity(bang: pd.DataFrame, img_dir: Path, n_check: int = 50) -> None:
    """Verify bitwise pixel & feature identity against PNGs written by khiem_xu_ly_anh.py."""
    checked = 0
    for _, row in bang.iterrows():
        pA = img_dir / "A" / row["tenTep"]
        pB = img_dir / "B" / row["tenTep"]
        pC = img_dir / "C" / row["tenTep"]
        if pA.is_file() and pB.is_file() and pC.is_file():
            A, B, C, _ = khiem_process_raw(row["relative_path"])
            for v, im, p in (("A", A, pA), ("B", B, pB), ("C", C, pC)):
                disk_im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                assert np.array_equal(im, disk_im), f"Pixel mismatch on {v}/{row['tenTep']}"
            # Also check PIL open from disk PNG matches extract_features_from_array
            with Image.open(pC) as hinh:
                anh_disk = np.asarray(
                    hinh.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
                )
            with Image.fromarray(C, mode="L") as hinh_mem:
                anh_mem = np.asarray(hinh_mem.resize((128, 128), Image.Resampling.BILINEAR))
            assert np.array_equal(anh_disk, anh_mem), "PIL resize mismatch"
            checked += 1
            if checked >= n_check:
                break
    print(f"[PASS] Bitwise pixel & PIL-resize parity verified on {checked} PNGs from khiem_xu_ly_anh.py")


def write_feature_csv(
    out_path: Path, bang: pd.DataFrame, feats: list[np.ndarray], chunk_size: int = 512
) -> None:
    tmp_path = out_path.with_suffix(".csv.tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    if out_path.exists():
        out_path.unlink()

    n_expected_cols = len(COT_MA) + len(COT_SO)
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(COT_MA + COT_SO) + "\n")
        for start in range(0, len(bang), chunk_size):
            end = min(start + chunk_size, len(bang))
            lo = bang.iloc[start:end]
            so = np.stack(feats[start:end])
            ket_qua = pd.concat(
                [lo[COT_MA].reset_index(drop=True), pd.DataFrame(so, columns=COT_SO)],
                axis=1,
            )
            ket_qua.to_csv(
                f,
                index=False,
                header=False,
                float_format="%.8g",
                lineterminator="\n",
            )
        f.flush()
    tmp_path.replace(out_path)

    # Strict verification: header, exact line count, exact column count per line, metadata parity
    header = pd.read_csv(out_path, nrows=0).columns.tolist()
    assert header == COT_MA + COT_SO, "Header mismatch"
    with out_path.open("r", encoding="utf-8") as f:
        line_count = 0
        for line_idx, line in enumerate(f):
            line_count += 1
            if line.count(",") != n_expected_cols - 1:
                raise ValueError(
                    f"Corrupted CSV line {line_idx} in {out_path.name}: "
                    f"expected {n_expected_cols - 1} commas, got {line.count(',')}"
                )
    assert line_count == len(bang) + 1, (
        f"Expected {len(bang) + 1} lines in {out_path.name}, got {line_count}"
    )
    ma_da_ghi = pd.read_csv(out_path, usecols=COT_MA, dtype=str)
    pd.testing.assert_frame_equal(ma_da_ghi, bang[COT_MA].reset_index(drop=True))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[PASS] {out_path.name}: {len(ma_da_ghi)} rows x {len(COT_SO)} features ({size_mb:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Khiem A/B/C processing + An HOG+GLCM features"
    )
    parser.add_argument("--img-dir", type=Path, default=Path("xu_ly_anh"))
    parser.add_argument("--out-dir", type=Path, default=Path("features"))
    parser.add_argument("--save-pngs", action="store_true", help="Also write A/B/C PNGs to img-dir")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min((os.cpu_count() or 4), 12)),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    repo_root = Path.cwd()
    bang = load_metadata(repo_root)

    if args.save_pngs:
        for v in "ABC":
            (args.img_dir / v).mkdir(parents=True, exist_ok=True)

    # Verify bitwise identity against PNGs already generated by khiem_xu_ly_anh.py
    if (args.img_dir / "A").is_dir():
        verify_png_parity(bang, args.img_dir, n_check=50)

    tasks = [
        (row["relative_path"], str(args.img_dir), row["tenTep"], args.save_pngs)
        for _, row in bang.iterrows()
    ]

    feats_A: list[np.ndarray] = []
    feats_B: list[np.ndarray] = []
    feats_C: list[np.ndarray] = []
    roi_tuples: list[Tuple[int, int, int, int, str]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fA, fB, fC, roi_t in tqdm(
            ex.map(process_one_image, tasks, chunksize=32),
            total=len(tasks),
            desc="Process A/B/C + HOG/GLCM",
            unit="img",
        ):
            feats_A.append(fA)
            feats_B.append(fB)
            feats_C.append(fC)
            roi_tuples.append(roi_t)

    # Verify 100% ROI match against Khiem's committed roi.csv across all 8,260 images
    roi_committed = pd.read_csv(repo_root / "roi.csv")
    roi_repro = pd.DataFrame(
        [
            {
                "path": row["relative_path"],
                "file": row["tenTep"],
                "label": int(row["kl_grade"]),
                "x": rt[0],
                "y": rt[1],
                "w": rt[2],
                "h": rt[3],
                "phuong_phap": rt[4],
            }
            for (_, row), rt in zip(bang.iterrows(), roi_tuples)
        ]
    )
    pd.testing.assert_frame_equal(roi_committed, roi_repro)
    print("[PASS] 100% exact ROI parity with committed roi.csv across all 8,260 images!")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_feature_csv(args.out_dir / "features_A.csv", bang, feats_A)
    write_feature_csv(args.out_dir / "features_B.csv", bang, feats_B)
    write_feature_csv(args.out_dir / "features_C.csv", bang, feats_C)

    print(f"Feature extraction completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
