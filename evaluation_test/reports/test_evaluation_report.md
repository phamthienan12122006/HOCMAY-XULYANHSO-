# Báo cáo Đánh giá Kết quả Mô hình Học máy trên Tập Test — Phân loại Thoái hóa Khớp gối (KL 0–4)

**Đề tài:** Phân loại mức độ thoái hóa khớp gối từ ảnh X-quang theo thang Kellgren–Lawrence (KL 0–4)  
**Nhóm thực hiện:** Phạm Nguyễn Hoàng Kim, Khiêm, Ân  
**Ngày đánh giá:** 02/12/2026  
**Môi trường thực thi:** Python `3.11.9`, `scikit-learn 1.9.1`, `numpy 2.4.6`, `pandas 3.0.6`, `joblib 1.6.0`, `opencv-python 5.1.0`, `scikit-image 0.26.0` (`random_state = 42`)

---

## 1. Mục tiêu Đánh giá

Báo cáo này trình bày kết quả đánh giá độc lập cuối cùng trên tập **Test** đối với cấu hình mô hình tốt nhất đã được khóa từ bước **Validation** (trong tổng số 12 thí nghiệm gồm 3 nhánh xử lý ảnh × 4 thuật toán học máy cổ điển). Các mục tiêu cụ thể gồm:

1. Đo lường hiệu năng tổng quát hóa thực tế của mô hình đã khóa trên bệnh nhân hoàn toàn chưa từng thấy trong quá trình huấn luyện và lựa chọn siêu tham số, sử dụng đồng thời các chỉ số đa lớp và chỉ số có tính thứ bậc (**Accuracy**, **Macro-F1**, **Quadratic Weighted Kappa – QWK**, **Weighted-F1**, **Macro Precision/Recall**, và **MAE theo bậc KL**).
2. Phân tích ma trận nhầm lẫn (số lượng mẫu và chuẩn hóa theo tỷ lệ phần trăm trên từng lớp thực tế) để xác định hiệu suất và cấu trúc nhầm lẫn giữa 5 bậc **KL-0 đến KL-4**.
3. Phân tích sâu các trường hợp dự đoán sai thông qua đối chiếu xác suất dự đoán, chỉ số chất lượng ảnh và **quan sát trực tiếp ảnh X-quang gốc**, từ đó chỉ ra nguyên nhân khả dĩ, hạn chế của biểu diễn HOG + GLCM và định hướng cải thiện có cơ sở thực nghiệm.

---

## 2. Mô tả Tập Test và Quy trình Đánh giá

### 2.1. Quy mô và cấu trúc tập Test
- **Nguồn dữ liệu:** Phân tập chuẩn `KneeXrayData/ClsKLData/kneeKL224/test` từ *Knee Osteoarthritis Severity Grading Dataset* (Pingjun Chen, Mendeley Data DOI `10.17632/56rmx5bjcr.1`, nguồn gốc OAI), được kiểm chứng và cố định trong `data/metadata/manifest.csv` và `data/metadata/split.csv`.
- **Số lượng mẫu Test:** **1,656 ảnh** PNG grayscale (`224×224`, 1 kênh `L`) thuộc **828 bệnh nhân** (mỗi bệnh nhân có đúng 2 ảnh: gối trái `L` và gối phải `R`), chiếm **20.05%** toàn bộ 8,260 ảnh.
- **Kiểm tra chống rò rỉ dữ liệu:**
  - Số bệnh nhân trùng lặp giữa `(Train + Validation)` (`3,302` bệnh nhân / `6,604` ảnh) và `Test` (`828` bệnh nhân / `1,656` ảnh): **0 bệnh nhân**.
  - Mọi ánh xạ giữa đặc trưng (`features_A.csv`), nhãn thật (`split.csv`), đường dẫn ảnh (`manifest.csv`), tọa độ khe khớp (`roi.csv`) và dự đoán đều được ghép chặt chẽ **1-1 theo `image_id`** (tuyệt đối không ghép theo thứ tự dòng).
  - Xác minh 100% ảnh gốc tồn tại, đọc được và không có `NaN`/`Inf` trong 1,772 đặc trưng đầu vào.

| Lớp KL | Mô tả lâm sàng | Train (`n = 5,778`) | Validation (`n = 826`) | Test (`n = 1,656`) | Tỷ lệ trên Test (%) |
|---|---|---:|---:|---:|---:|
| `KL-0` | Normal | 2,286 | 328 | **639** | 38.59% |
| `KL-1` | Doubtful | 1,046 | 153 | **296** | 17.87% |
| `KL-2` | Minimal | 1,516 | 212 | **447** | 26.99% |
| `KL-3` | Moderate | 757 | 106 | **223** | 13.47% |
| `KL-4` | Severe | 173 | 27 | **51** | 3.08% |
| **Tổng cộng** | | **5,778** | **826** | **1,656** | **100.00%** |

*Nhận xét:* Tập Test giữ nguyên tỷ lệ mất cân bằng lớp mạnh của bộ dữ liệu gốc (`KL-0` gấp **12.53 lần** `KL-4`), khẳng định yêu cầu bắt buộc phải đánh giá song song **Macro-F1** và **QWK** bên cạnh **Accuracy**.

### 2.2. Quy trình đánh giá nghiêm ngặt (không rò rỉ Test)
1. Khóa cấu hình và siêu tham số tốt nhất **duy nhất từ kết quả Validation** (`results/validation_results.csv`).
2. Tải trực tiếp mô hình đã huấn luyện lại trên `Train + Validation` (`models/best_model.joblib`, trong đó `StandardScaler` chỉ `fit` trên `Train + Validation`).
3. Không huấn luyện lại, không điều chỉnh siêu tham số và không thử thêm mô hình khác trên tập Test.
4. Dự đoán trên 1,656 ảnh Test, kiểm chứng khớp tuyệt đối 100% giữa `predict()`, `argmax(predict_proba())` và `results/test_predictions.csv`, rồi tính toàn bộ chỉ số và ma trận nhầm lẫn từ cùng một tập dự đoán duy nhất (`evaluation_test/results/test_predictions_detailed.csv`).

---

## 3. Mô hình được Sử dụng và Lý do Lựa chọn từ Validation

### 3.1. Tóm tắt 12 thí nghiệm trên Validation (`n = 826`)
Pipeline đầu vào sử dụng đặc trưng **HOG (1,764 chiều) + GLCM (8 chiều) = 1,772 đặc trưng** tái lập chính xác từ `khiem_xu_ly_anh.py` và `notebooks/03_An_TrichDacTrung.ipynb`.

> **Ghi chú minh bạch về định nghĩa 3 nhánh xử lý ảnh trong pipeline thực tế:**
> Theo thiết kế thực tế trong mã nguồn của Khiêm (`khiem_xu_ly_anh.py`) và Ân (`notebooks/03_An_TrichDacTrung.ipynb`), 3 nhánh ảnh bàn giao đều ở kích thước toàn ảnh `224×224`: **A** = Ảnh xám gốc; **B** = Ảnh xám + CLAHE (`clipLimit=2.0, tile=(8,8)`); **C** = Ảnh xám + CLAHE + lọc nhiễu Bilateral (`d=7, σ=50`). Tọa độ khung ROI (`156×78`) được Khiêm lưu tại `roi.csv` nhưng **chưa được cắt** vào nhánh C. Do đó báo cáo này chỉ kết luận đúng trên thực nghiệm hiện có đối với A (ảnh gốc), B (CLAHE) và C (CLAHE + Bilateral toàn ảnh), không suy diễn chưa kiểm chứng về hiệu quả cắt ROI.

| Nhánh ảnh (Thực tế trong pipeline) | Thuật toán | Siêu tham số tốt nhất (Val) | Accuracy (Val) | Macro-F1 (Val) | QWK (Val) | MAE (Val) |
|---|---|---|---:|---:|---:|---:|
| **A – Ảnh gốc** | **Logistic Regression** | `C=0.1, solver="lbfgs"` | **0.4891** | **0.4793** | **0.5832** | **0.7167** |
| A – Ảnh gốc | Gaussian Naive Bayes | `var_smoothing=1e-9` | 0.3826 | 0.3626 | 0.3987 | 0.9492 |
| A – Ảnh gốc | Decision Tree | `max_depth=20, min_samples_leaf=5` | 0.3608 | 0.3314 | 0.2748 | 1.0121 |
| A – Ảnh gốc | KNN | `n_neighbors=7, metric="cosine"` | 0.4407 | 0.3208 | 0.3636 | 0.9044 |
| B – CLAHE | Logistic Regression | `C=0.1, solver="lbfgs"` | 0.4661 | 0.4515 | 0.5758 | 0.7409 |
| B – CLAHE | Gaussian Naive Bayes | `var_smoothing=1e-9` | 0.3862 | 0.3647 | 0.4604 | 0.9116 |
| B – CLAHE | Decision Tree | `max_depth=10, min_samples_leaf=5` | 0.3511 | 0.3233 | 0.2629 | 1.0363 |
| B – CLAHE | KNN | `n_neighbors=3, metric="cosine"` | 0.4019 | 0.3202 | 0.2598 | 1.0024 |
| C – CLAHE + Bilateral *(toàn ảnh)* | Logistic Regression | `C=0.1, solver="lbfgs"` | 0.4528 | 0.4544 | 0.5448 | 0.7663 |
| C – CLAHE + Bilateral *(toàn ảnh)* | KNN | `n_neighbors=15, metric="cosine"` | 0.4552 | 0.3620 | 0.3475 | 0.9177 |
| C – CLAHE + Bilateral *(toàn ảnh)* | Gaussian Naive Bayes | `var_smoothing=1e-9` | 0.3910 | 0.3587 | 0.4295 | 0.9346 |
| C – CLAHE + Bilateral *(toàn ảnh)* | Decision Tree | `max_depth=20, min_samples_leaf=5` | 0.3644 | 0.2989 | 0.3017 | 0.9867 |

### 3.2. Lý do lựa chọn cấu hình cuối cùng
- Theo quy tắc ưu tiên **Macro-F1 cao nhất trên Validation** (hòa điểm ưu tiên **QWK**), tổ hợp **Nhánh A (Ảnh gốc `224×224`) + Logistic Regression (`StandardScaler`, `C=0.1`, `solver="lbfgs"`, `max_iter=5000`, `random_state=42`)** đứng đầu tuyệt đối trên cả 4 chỉ số (`Macro-F1 = 0.4793`, `QWK = 0.5832`, `Accuracy = 0.4891`, `MAE = 0.7167`), không có đồng hạng và vượt mô hình xếp thứ hai (`C | Logistic Regression`) `+0.0249` Macro-F1 và `+0.0384` QWK.
- Trên tập Validation, tiền xử lý **CLAHE (B)** làm giảm Macro-F1 của Logistic Regression (`0.4793 → 0.4515`) và KNN (`QWK 0.3636 → 0.2598`), có thể do HOG đã chuẩn hóa tương phản cục bộ `L2-Hys` trong khi CLAHE khuếch đại nhiễu hạt (`glcm_contrast_d2` cực đại tăng từ `1.003` lên `2.159`). Thêm **Bilateral (C)** cải thiện đáng kể KNN (`Macro-F1 0.3208 → 0.3620`) nhưng vẫn làm giảm Logistic Regression (`0.4544 < 0.4793`) và Decision Tree (`0.2989`) so với ảnh gốc A.

---

## 4. Bảng Kết quả các Chỉ số trên Tập Test

Số liệu trích trực tiếp từ `evaluation_test/results/test_metrics.csv` (`n = 1,656` ảnh Test):

| Chỉ số đánh giá | Validation (`n = 826`) | Test cuối cùng (`n = 1,656`) | Chênh lệch (Test − Val) |
|---|---:|---:|---:|
| **Accuracy** | 0.4891 | **0.4903** (`812 / 1,656`) | +0.0012 |
| Macro Precision | 0.4990 | **0.4725** | -0.0265 |
| Macro Recall | 0.4665 | **0.4393** | -0.0271 |
| **Macro-F1** | **0.4793** | **0.4503** | -0.0290 |
| Weighted-F1 | 0.4809 | **0.4772** | -0.0036 |
| **Quadratic Weighted Kappa (QWK)** | **0.5832** | **0.6055** | **+0.0223** |
| **Mean Absolute Error (MAE theo bậc KL)** | 0.7167 | **0.6993** | **-0.0174** |
| Tỷ lệ sai lệch trong phạm vi ±1 bậc KL (`|err| ≤ 1`) | — | **83.27%** (`1,379 / 1,656`) | — |
| Sai số có dấu trung bình (`mean(y_pred − y_true)`) | — | **-0.1002** | — |

### Giải thích ba chỉ số trọng tâm
1. **Accuracy = 0.4903 (49.03%, 812/1,656 ảnh):** Gần một nửa ảnh Test được phân loại đúng chính xác bậc KL trên bài toán 5 lớp (cao hơn nhiều so với đoán theo lớp đa số `KL-0` là `38.59%`, nhưng vẫn còn khiêm tốn đối với yêu cầu ứng dụng lâm sàng độc lập).
2. **Macro-F1 = 0.4503:** Trung bình không trọng số của F1 trên cả 5 lớp KL thấp hơn Accuracy `4.00` điểm phần trăm. Nguyên nhân trực tiếp là hiệu năng rất thấp ở lớp `KL-1` (`F1 = 0.1758`) và Recall hạn chế ở lớp hiếm `KL-4` (`Recall = 0.4510`, `F1 = 0.5349`), điều mà Accuracy hay Weighted-F1 (`0.4772`) che khuất một phần do lớp đa số `KL-0` chiếm gần `39%`.
3. **Quadratic Weighted Kappa (QWK) = 0.6055:** Đạt mức **đồng thuận khá (moderate-to-substantial)** theo thang Landis–Koch và **tăng +0.0223 so với Validation (`0.5832`)** sau khi huấn luyện lại trên `Train + Validation`. QWK cao hơn đáng kể so với Accuracy vì phần lớn dự đoán sai chỉ lệch 1 bậc KL liền kề (**83.27%** ảnh Test nằm trong phạm vi `±1` bậc KL; `MAE = 0.6993` bậc; chỉ có `35/1,656` ảnh hay `2.11%` lệch từ 3 bậc trở lên).

---

## 5. Ma trận Nhầm lẫn và Nhận xét

Bảng số lượng mẫu (`evaluation_test/results/confusion_matrix.csv`, tổng = **1,656**):

| Nhãn thực tế \ Dự đoán | KL-0 | KL-1 | KL-2 | KL-3 | KL-4 | Tổng thực tế |
|---|---:|---:|---:|---:|---:|---:|
| **KL-0 (Normal)** | **453** | 88 | 80 | 17 | 1 | **639** |
| **KL-1 (Doubtful)** | 161 | **45** | 77 | 12 | 1 | **296** |
| **KL-2 (Minimal)** | 120 | 61 | **187** | 76 | 3 | **447** |
| **KL-3 (Moderate)** | 14 | 21 | 77 | **104** | 7 | **223** |
| **KL-4 (Severe)** | 1 | 1 | 6 | 20 | **23** | **51** |
| **Tổng dự đoán** | **749** | **216** | **427** | **229** | **35** | **1,656** |

![Ma trận nhầm lẫn — Số lượng mẫu](../figures/confusion_matrix_count.png)
![Ma trận nhầm lẫn — Chuẩn hóa theo lớp thực tế (%)]](../figures/confusion_matrix_normalized.png)

### Nhận xét từ ma trận nhầm lẫn
- **Cấu trúc dải chéo (band-diagonal) rõ rệt:** Khối lượng dự đoán tập trung mạnh dọc đường chéo chính và hai đường chéo kế cận (`KL-i` nhầm sang `KL-(i±1)` chiếm **567 / 844 = 67.18%** tổng số lỗi), cho thấy mô hình nắm bắt được phần nào trật tự tăng dần của mức độ thoái hóa.
- **Xu hướng dự đoán thấp hơn thực tế (Under-prediction bias):** Trong **844** ca sai, có **482 ca (57.11%)** bị dự đoán thấp hơn nhãn thật so với **362 ca (42.89%)** dự đoán cao hơn (`sai số có dấu trung bình = -0.1002`). Đặc biệt, số ảnh bị gán nhãn `KL-0` là **749** ảnh (vượt quá thực tế `639` ảnh tới `+17.2%`), trong khi `KL-1` (`216` vs `296`, `-27.0%`) và `KL-4` (`35` vs `51`, `-31.4%`) bị dự đoán thiếu rõ rệt.
- **Các cặp nhầm lẫn lớn nhất:**
  1. `KL-1 → KL-0`: **161 ca** (`19.08%` tổng số lỗi; `54.4%` toàn bộ ảnh KL-1).
  2. `KL-2 → KL-0`: **120 ca** (`14.22%` tổng số lỗi; `26.8%` ảnh KL-2 — lỗi lệch 2 bậc đáng chú ý nhất).
  3. `KL-0 → KL-1`: **88 ca** (`10.43%`) và `KL-0 → KL-2`: **80 ca** (`9.48%`).
  4. `KL-1 → KL-2` (**77 ca**), `KL-3 → KL-2` (**77 ca**, `34.5%` ảnh KL-3) và `KL-2 → KL-3` (**76 ca**).
  5. `KL-4 → KL-3`: **20 ca** (`39.2%` số ca KL-4 bị hạ xuống mức trung bình).

---

## 6. Phân tích Hiệu suất theo Từng Lớp KL

Trích trực tiếp từ `evaluation_test/results/per_class_metrics.csv`:

| Lớp KL | Support | Đúng | Sai | Precision | Recall | F1-score | Dự đoán thấp hơn | Dự đoán cao hơn | Nhầm phổ biến nhất |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **KL-0 (Normal)** | 639 | 453 | 186 | 0.6048 | **0.7089** | **0.6527** | 0 (0.0%) | 186 (29.1%) | KL-1 (88, 13.8%) |
| **KL-1 (Doubtful)** | 296 | 45 | 251 | **0.2083** | **0.1520** | **0.1758** | 161 (54.4%) | 90 (30.4%) | **KL-0 (161, 54.4%)** |
| **KL-2 (Minimal)** | 447 | 187 | 260 | 0.4379 | 0.4183 | 0.4279 | 181 (40.5%) | 79 (17.7%) | KL-0 (120, 26.8%) |
| **KL-3 (Moderate)** | 223 | 104 | 119 | 0.4541 | 0.4664 | 0.4602 | 112 (50.2%) | 7 (3.1%) | KL-2 (77, 34.5%) |
| **KL-4 (Severe)** | 51 | 23 | 28 | **0.6571** | 0.4510 | **0.5349** | 28 (54.9%) | 0 (0.0%) | **KL-3 (20, 39.2%)** |

![Hiệu suất theo từng lớp KL trên tập Test](../figures/per_class_performance.png)

- **Phân loại tốt nhất:** `KL-0` đạt `F1 = 0.6527` (`Recall = 70.9%`) nhờ số lượng mẫu huấn luyện lớn nhất và khe khớp mở rộng rõ; `KL-4` đạt `Precision = 0.6571` (cao nhất 5 lớp) và `F1 = 0.5349` nhờ biến dạng hình học nặng dễ phân biệt khi mô hình đã chọn, nhưng Recall chỉ đạt `45.1%` do số mẫu ít (`54.9%` ca KL-4 bị đánh giá thấp hơn).
- **Mức trung bình:** `KL-3` (`F1 = 0.4602`) và `KL-2` (`F1 = 0.4279`) đạt mức cân bằng giữa Precision và Recall (~`0.42–0.47`), nhưng hơn `40–50%` mẫu vẫn bị đẩy xuống bậc thấp hơn.
- **Khó phân loại nhất:** `KL-1` (`F1 = 0.1758`, `Recall = 15.2%`) là điểm nghẽn nghiêm trọng nhất — tới **80.4%** ảnh `KL-1` bị kéo sang hai lớp kề `KL-0` (`54.4%`) và `KL-2` (`26.0%`), đúng với đặc tính ranh giới "nghi ngờ (doubtful)" rất khó phân tách trên thang KL.

---

## 7. Phân tích các Trường hợp Dự đoán Sai

Chi tiết đầy đủ của toàn bộ **844** mẫu sai (kèm xác suất 5 lớp và ghi chú) được lưu tại `evaluation_test/results/misclassified_samples.csv` và báo cáo chuyên sâu `evaluation_test/reports/error_analysis_report.md`.

![Phân tích cấu trúc lỗi trên tập Test](../figures/error_analysis.png)
![Bộ sưu tập 8 trường hợp dự đoán sai tiêu biểu](../figures/misclassified_gallery.png)

### Tóm lược phát hiện chính từ phân tích định lượng và quan sát trực tiếp 8 ảnh X-quang tiêu biểu
1. **Cấu trúc sai số trên 844 ca sai:** `567` ca (`67.18%`) lệch 1 bậc, `242` ca (`28.67%`) lệch 2 bậc, `33` ca (`3.91%`) lệch 3 bậc và chỉ `2` ca (`0.24%`) lệch cực đoan 4 bậc (`9519310L`: KL-4→KL-0 và `9263153L`: KL-0→KL-4).
2. **Độ tự tin cao khi dự đoán sai:** Xác suất cực đại trung bình ở nhóm dự đoán sai vẫn lên tới `0.6773` (so với `0.7413` ở nhóm đúng), nhiều ca sai nặng có xác suất `0.81–0.999`, phản ánh sự quá tự tin của bộ phân lớp tuyến tính softmax trên không gian HOG 1,772 chiều.
3. **Vai trò thực sự của chất lượng ảnh:** Trên toàn cục 1,656 ảnh, tỷ lệ ảnh tương phản thấp (`std < 15`: `1.48%` đúng vs `1.42%` sai) và ảnh mờ (`Laplacian var < 20`: `22.41%` đúng vs `22.87%` sai) **gần như tương đương giữa hai nhóm** — chứng tỏ chất lượng ảnh không phải nguyên nhân bao trùm của mọi lỗi. Tuy nhiên, khi kiểm tra **các ca lỗi nặng (`|err| ≥ 2–4`)**, quan sát trực tiếp phát hiện rõ ảnh quá sáng mất vân xương (`9169499L`, `mean=238.2, lap=4.3`) và ảnh quá tối/tương phản cực thấp (`9421281L`, `mean=52.1, std=10.0`).
4. **Dị vật phẫu thuật kim loại trong ảnh X-quang:** Khi mở trực tiếp ảnh `9663428L` (`KL-3 → KL-2`, `p=0.993`), phát hiện **2 vít phẫu thuật kim loại sáng trắng** cắm dọc trong xương đùi và xương chày; biên sắc mạnh nhân tạo của vít làm méo đặc trưng HOG trung tâm và GLCM (trong khi khung ROI trong `roi.csv` nằm gọn giữa khe khớp và loại trừ được hai vít này).
5. **Dịch chuyển vị trí khe khớp & hẹp bất đối xứng một khoang:** Các ca lệch 3–4 bậc như `9519310L` (`KL-4→0`) và `9018389L` (`KL-3→0`, ảnh rất nét `lap=89.9`) đều có đường khe khớp dịch xuống sát biên dưới (`roi_y = 116`) và tình trạng hẹp lệch một bên khoang khớp — cho thấy điểm yếu cố hữu của HOG lưới cố định vốn **không bất biến dịch chuyển**.

![So sánh tiền xử lý A/B/C và vị trí ROI ở 5 ca sai tiêu biểu](../figures/preprocessing_comparison_errors.png)

---

## 8. Hạn chế của Mô hình và Hướng Cải thiện

### 8.1. Hạn chế của phương pháp hiện tại
1. **Biểu diễn thủ công HOG + GLCM trên toàn ảnh `128×128`:**
   - HOG chia ảnh theo lưới không gian cố định (`cell 16×16`) nên rất nhạy cảm với dịch chuyển vị trí khe khớp (`roi_y`), góc nghiêng chụp và các dị vật ngoài khớp (như vít kim loại ở `9663428L`, viền đen ở `9263153L`).
   - Giảm kích thước xuống `128×128` làm mờ đi các gai xương rất nhỏ và hẹp khe khớp tinh tế vốn là tiêu chuẩn phân biệt `KL-1` với `KL-0`/`KL-2`.
   - GLCM chỉ tính trung bình 8 đại lượng trên toàn ảnh nên trộn lẫn mô mềm, thân xương và vùng khe khớp.
2. **Mất cân bằng lớp và hàm mất mát danh nghĩa (Nominal Loss):** Logistic Regression chuẩn tối ưu Cross-Entropy không trọng số và coi sai lệch `KL-4 → KL-0` bình đẳng với `KL-4 → KL-3`, dẫn đến thiên lệch hạ bậc (`57.11%` lỗi là under-prediction) và bỏ sót `54.9%` ca `KL-4`.
3. **Chưa đánh giá được nhánh cắt ROI thực sự:** Như đã ghi rõ ở Mục 3.1, nhánh C hiện tại là `CLAHE + Bilateral` toàn ảnh nên chưa kiểm chứng được tác động của việc cắt đúng vùng khớp gối `156×78` theo `roi.csv`.

### 8.2. Hướng cải thiện hợp lý cho nghiên cứu tiếp theo
1. **Cắt và chuẩn hóa căn chỉnh ROI quanh khe khớp (theo `roi.csv` hoặc bộ dò tự động):** Tập trung đặc trưng vào đúng khe khớp, giảm nhiễu từ viền ảnh, thân xương và dị vật phẫu thuật ngoài khớp, đồng thời khắc phục lỗi dịch chuyển vị trí dọc đối với HOG.
2. **Xử lý mất cân bằng lớp và mô hình hóa tính thứ bậc (Ordinal):** Khảo sát có hệ thống trên Validation việc dùng `class_weight="balanced"` (thí nghiệm thăm dò tách biệt trên Validation đã cho thấy `Macro-F1` tăng từ `0.4793 → 0.4891` và `QWK` từ `0.5832 → 0.6035` với nhánh A), hoặc các mô hình **Ordinal Logistic Regression / CORAL** tối ưu trực tiếp khoảng cách bậc KL.
3. **Chuyển sang mô hình học đặc trưng sâu (CNN / Vision Transformer) hoặc kết hợp đặc trưng:** Fine-tune các mạng tiền huấn luyện (ResNet, DenseNet, ConvNeXt) trên ảnh X-quang độ phân giải gốc `224×224` kèm tăng cường dữ liệu chuẩn hóa độ sáng/tương phản và hàm mất mát thứ bậc (Ordinal Loss / QWK Loss) để vượt qua giới hạn của đặc trưng thủ công ở lớp `KL-1` và `KL-4`.
4. **Kiểm soát chất lượng đầu vào (QC):** Phát hiện tự động ảnh cháy sáng cực đoan (`mean > 220`, `Laplacian < 10`), quá tối (`std < 15`) hoặc chứa dụng cụ kết hợp xương kim loại để cảnh báo trước khi phân loại.

---

## 9. Kết luận

Đánh giá độc lập trên toàn bộ **1,656 ảnh Test** (828 bệnh nhân hoàn toàn tách biệt) khẳng định mô hình đã khóa từ Validation — **Logistic Regression (`C = 0.1`, `StandardScaler`) trên nhánh A (ảnh gốc `224×224`, HOG + GLCM)** — đạt hiệu năng khái quát hóa ổn định với **Accuracy = 0.4903**, **Macro-F1 = 0.4503**, **QWK = 0.6055** và **MAE = 0.6993** (`83.27%` dự đoán nằm trong phạm vi `±1` bậc KL). Kết quả cho thấy phương pháp học máy cổ điển với HOG + GLCM có thể nhận diện khá tốt hai cực `KL-0` (`F1 = 0.6527`) và `KL-4` (Precision `0.6571`), nhưng còn bộc lộ rõ ba hạn chế chính: nhầm lẫn rất mạnh ở bậc ranh giới `KL-1` (`F1 = 0.1758`), xu hướng dự đoán thấp hơn thực tế (`57.11%` lỗi) do mất cân bằng lớp, và nhạy cảm với chất lượng phơi sáng cực đoan, dịch chuyển khe khớp cũng như dị vật kim loại khi dùng đặc trưng toàn ảnh. Đây là nền tảng thực nghiệm rõ ràng để nâng cấp sang cắt ROI căn chỉnh khe khớp, mô hình thứ bậc và học sâu ở giai đoạn tiếp theo.
