# Đánh giá trên Tập Test & Phân tích Lỗi (`evaluation_test/`)

Thư mục này chứa toàn bộ kết quả đánh giá **một lần duy nhất** trên tập **Test độc lập (`n = 1,656` ảnh, `828` bệnh nhân)** của mô hình học máy đã khóa từ Validation, kèm phân tích định lượng và quan sát trực quan các trường hợp dự đoán sai.

## Mô hình được đánh giá (đã khóa từ Validation)
- **Tệp mô hình:** `models/best_model.joblib` (huấn luyện lại trên `Train + Validation` `6,604` ảnh, không dùng Test để chọn hay tinh chỉnh siêu tham số).
- **Nhánh ảnh:** **A** — Ảnh xám gốc (`224×224`, `1,772` đặc trưng HOG + GLCM).
- **Thuật toán:** `StandardScaler` + `LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, random_state=42)`.
- **Kết quả chính trên Test (`n = 1,656`):**
  - **Accuracy:** `0.4903` (`812` đúng / `844` sai)
  - **Macro-F1:** `0.4503` (Macro Precision `0.4725`, Macro Recall `0.4393`, Weighted-F1 `0.4772`)
  - **QWK:** `0.6055` | **MAE (KL):** `0.6993` | **Trong phạm vi `±1` bậc KL:** `83.27%` (`1,379 / 1,656`)

## Cấu trúc thư mục
```text
evaluation_test/
├── README.md
├── results/
│   ├── test_metrics.csv                  # Toàn bộ chỉ số tổng hợp trên Test
│   ├── per_class_metrics.csv             # Precision, Recall, F1 và hướng lệch từng lớp KL 0–4
│   ├── confusion_matrix.csv              # Ma trận nhầm lẫn 5×5 (tổng = 1,656)
│   ├── misclassified_samples.csv         # Danh sách 844 ảnh dự đoán sai + xác suất 5 lớp + ghi chú
│   └── test_predictions_detailed.csv     # Bảng đối chiếu đầy đủ 1,656 ảnh Test
├── figures/
│   ├── confusion_matrix_count.png        # Ma trận nhầm lẫn (số lượng mẫu)
│   ├── confusion_matrix_normalized.png   # Ma trận nhầm lẫn chuẩn hóa theo lớp thực tế (%)
│   ├── per_class_performance.png         # Hiệu suất & tỷ lệ đúng/lệch theo từng lớp KL
│   ├── error_analysis.png                # 12 cặp nhầm lớn nhất & phân bố sai số có dấu
│   ├── misclassified_gallery.png         # Bộ sưu tập 8 trường hợp sai tiêu biểu (đã quan sát trực tiếp)
│   └── preprocessing_comparison_errors.png # Đối chiếu A / B / C / C+ROI ở 5 ca sai tiêu biểu
├── error_examples/
│   ├── 9519310L.png ... 9711506L.png     # 8 thẻ minh họa đơn lẻ các ca lỗi tiêu biểu (tracked in git)
│   └── all_misclassified/                # (gitignored) 844 ảnh sai cá thể tạo cục bộ để tránh push dữ liệu OAI
├── reports/
│   ├── test_evaluation_report.md         # Báo cáo học thuật đầy đủ cho phần Experiments
│   └── error_analysis_report.md          # Báo cáo phân tích lỗi định lượng & quan sát trực quan
└── scripts/
    ├── evaluate_test.py                  # Đánh giá mô hình khóa trên Test & xuất bảng chỉ số
    ├── generate_confusion_matrix.py      # Tạo ma trận nhầm lẫn CSV + 2 phiên bản PNG
    └── analyze_errors.py                 # Xuất misclassified_samples.csv, gallery & error_examples
```

## Hướng dẫn tái lập (chạy từ thư mục gốc repository)
```bash
python evaluation_test/scripts/evaluate_test.py
python evaluation_test/scripts/generate_confusion_matrix.py
python evaluation_test/scripts/analyze_errors.py
```

*(Lưu ý dữ liệu y khoa: Thư mục `evaluation_test/error_examples/all_misclassified/` chứa toàn bộ 844 ảnh X-quang sai được loại trừ khỏi Git trong `.gitignore` nhằm tuân thủ chính sách dữ liệu bên thứ ba OAI và giữ repository gọn nhẹ; có thể tái tạo trong vài giây bằng lệnh `analyze_errors.py` ở trên.)*
