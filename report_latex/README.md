# Project LaTeX — Báo cáo Khoa học Phân loại Mức độ Thoái hóa Khớp gối (KL 0–4)

Thư mục này chứa mã nguồn LaTeX hoàn chỉnh, hình ảnh, bảng biểu tự động sinh từ kết quả thực nghiệm và tệp PDF biên dịch sẵn cho báo cáo kết thúc hai học phần **Xử lý ảnh số** và **Học máy** (Trường Đại học Sư phạm TP.HCM).

## 1. Cấu trúc Thư mục

```text
report_latex/
├── main.tex                  # Tệp chính biên dịch toàn bộ báo cáo
├── config.tex                # Thông tin nhóm, giảng viên, font chữ, màu sắc, định dạng
├── references.bib            # Cơ sở dữ liệu tài liệu tham khảo BibTeX đã xác minh
├── frontmatter/
│   ├── cover.tex             # Trang bìa học thuật HCMUE (Logo chính thức + khung viền)
│   └── assignment.tex        # Bảng phân công công việc (đúng 03 thành viên)
├── chapters/
│   ├── 01_abstract.tex       # Tóm tắt (Abstract) & Từ khóa
│   ├── 02_introduction.tex   # Giới thiệu (Introduction)
│   ├── 03_related_works.tex  # Các nghiên cứu liên quan (Related Works)
│   ├── 04_methods.tex        # Phương pháp nghiên cứu (Methods)
│   ├── 05_experiments.tex    # Thực nghiệm và kết quả (Experiments)
│   ├── 06_conclusion.tex     # Kết luận (Conclusion)
│   └── 07_references.tex     # Tài liệu tham khảo (References)
├── figures/
│   ├── logo/                 # Logo_HCMUE.png & khung.jpg
│   ├── pipeline/             # Sơ đồ pipeline (vẽ trực tiếp bằng TikZ trong 04_methods.tex)
│   ├── preprocessing/        # Ảnh so sánh A/B/C và trực quan biểu đồ hướng HOG
│   ├── roi/                  # Minh họa hồ sơ cường độ dọc và định vị ROI
│   ├── results/              # Biểu đồ phân bố lớp, so sánh 12 mô hình, phân tích lỗi Test
│   └── confusion_matrix/     # Ma trận nhầm lẫn chuẩn hóa trên tập Test
├── tables/                   # Bảng LaTeX sinh tự động từ CSV/JSON kết quả thực nghiệm
├── scripts/
│   ├── generate_methods_figures.py       # Sinh hình minh họa Methods từ ảnh X-quang thật
│   └── generate_ml_tables_and_errors.py  # Đồng bộ CSV/bảng kết quả ML & biểu đồ đánh giá Test
└── build/
    └── report.pdf            # Bản PDF hoàn chỉnh sau biên dịch
```

## 2. Hướng dẫn Chỉnh sửa Thông tin Nhóm (Không cần biết sâu LaTeX)

Mở tệp **`config.tex`** và sửa trực tiếp các dòng tại **MỤC 1** (đầu tệp):

```latex
\newcommand{\MaHocPhan}{[ĐỂ TRỐNG]}
\newcommand{\LopHocPhan}{[ĐỂ TRỐNG]}
\newcommand{\GiangVienHuongDan}{[ĐỂ TRỐNG]}

\newcommand{\TVHaiTen}{[ĐỂ TRỐNG]}
\newcommand{\TVHaiMSSV}{[ĐỂ TRỐNG]}

\newcommand{\TVBaTen}{[ĐỂ TRỐNG]}
\newcommand{\TVBaMSSV}{[ĐỂ TRỐNG]}
```

Chỉ cần thay `[ĐỂ TRỐNG]` bằng họ tên, MSSV, tên giảng viên và mã lớp thực tế rồi biên dịch lại — cả **Trang bìa** lẫn **Bảng phân công công việc** sẽ tự động cập nhật đồng bộ.

## 3. Hướng dẫn Biên dịch PDF bằng XeLaTeX

Yêu cầu: **MiKTeX** hoặc **TeX Live** (có `xelatex` và `bibtex`) và font hệ thống **Times New Roman**.

Mở PowerShell tại thư mục `report_latex/` và chạy lần lượt:

```powershell
xelatex -interaction=nonstopmode -output-directory=build main.tex
bibtex build/main
xelatex -interaction=nonstopmode -output-directory=build main.tex
xelatex -interaction=nonstopmode -output-directory=build main.tex
Copy-Item build/main.pdf build/report.pdf -Force
```

Tệp kết quả cuối cùng là **`build/report.pdf`**.

## 4. Đồng bộ lại Bảng và Biểu đồ khi Chạy Thực nghiệm Mới

Nếu nhóm bổ sung thực nghiệm mới (ví dụ nhánh C cắt ROI theo `roi.csv`), chỉ cần chạy lại từ thư mục gốc repository:

```powershell
python report_latex/scripts/generate_methods_figures.py
python report_latex/scripts/generate_ml_tables_and_errors.py
```

Sau đó biên dịch lại theo Mục 3.
