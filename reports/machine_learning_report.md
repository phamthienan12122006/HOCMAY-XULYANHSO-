# Báo cáo Huấn luyện và Đánh giá 12 Mô hình Machine Learning — Phân loại Mức độ Thoái hóa Khớp gối (KL 0–4)

## 1. Mô tả Dữ liệu Đầu vào & Kiểm toán Toàn vẹn

### 1.1. Nguồn dữ liệu và đặc trưng
- **Bộ dữ liệu ảnh gốc:** Knee Osteoarthritis Severity Grading Dataset (Pingjun Chen, Mendeley Data DOI `10.17632/56rmx5bjcr.1`, nguồn gốc lâm sàng OAI), phần `ClsKLData/kneeKL224/` gồm **8,260** ảnh X-quang khớp gối grayscale (`224×224`, 1 kênh `L`, PNG) của **4,130** bệnh nhân (mỗi bệnh nhân có đúng 2 ảnh: gối trái `L` và gối phải `R`).
- **Quy trình tiền xử lý ảnh & trích xuất đặc trưng:**
  - Tiền xử lý ảnh sử dụng nguyên bản script của Khiêm (`khiem_xu_ly_anh.py`, commit `f32ca7a`), đã đối chiếu khớp **100%** từng dòng với `roi.csv` (8,260 dòng: `8,259` ảnh `profile`, `1` ảnh `fallback_giua` là `data/raw/KL_4/9671958L.png`) và khớp từng pixel trên 50 ảnh kiểm chứng.
  - Trích xuất đặc trưng sử dụng nguyên bản logic từ notebook của Ân (`notebooks/03_An_TrichDacTrung.ipynb`, commit `f3ca489`, tái lập cục bộ bằng `scripts/extract_features.py`): mỗi ảnh `224×224` được resize về `128×128` (`PIL.Image.Resampling.BILINEAR`), sau đó trích **1,772 đặc trưng số** (`float32`):
    - **1,764 đặc trưng HOG** (`hog_0000`–`hog_1763`): `orientations=9`, `pixels_per_cell=(16, 16)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`.
    - **8 đặc trưng GLCM** (`glcm_{contrast,homogeneity,energy,correlation}_d{1,2}`): lượng tử 16 mức (`anh // 16`), khoảng cách `d ∈ {1, 2}`, trung bình 4 góc `{0°, 45°, 90°, 135°}`, đối xứng và chuẩn hóa.

> **Lưu ý minh bạch về định nghĩa 3 phiên bản ảnh A / B / C:**
> Mô tả đề tài ban đầu dự kiến `A = Ảnh gốc`, `B = CLAHE + lọc nhiễu`, `C = Ảnh cắt ROI khe khớp`. Tuy nhiên, qua kiểm tra thực tế mã nguồn bàn giao trong repository (`khiem_xu_ly_anh.py` dòng 95–102 và `notebooks/03_An_TrichDacTrung.ipynb` Ô 3–Ô 5), pipeline của Khiêm và Ân thực tế tạo ra 3 phiên bản toàn ảnh `224×224`:
> - **Nhánh A:** Ảnh xám gốc (`224×224`).
> - **Nhánh B:** Ảnh xám + **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`, `224×224`).
> - **Nhánh C:** Ảnh xám + **CLAHE + lọc nhiễu Bilateral** (`d=7`, `sigmaColor=50`, `sigmaSpace=50`, `224×224` toàn ảnh — *chưa cắt ROI*; tọa độ ROI `156×78` chỉ được lưu riêng trong `roi.csv`).
>
> Theo thống nhất giữ đúng 100% pipeline Khiêm–Ân cho 12 thí nghiệm chính, toàn bộ báo cáo này ghi đúng bản chất thực tế của A/B/C và không gọi nhầm nhánh C là ảnh ROI.

### 1.2. Kết quả kiểm toán 10 tiêu chí đầu vào (`results/input_audit.json`)
Toàn bộ 10 tiêu chí kiểm tra đầu vào đều đạt **PASS**:

| STT | Tiêu chí kiểm toán | Kết quả thực tế | Trạng thái |
|---:|---|---|---|
| 1 | `image_id` duy nhất trong manifest, split và 3 bảng đặc trưng | `8,260` ID duy nhất ở cả 5 bảng | PASS |
| 2 | 3 bảng `features_A/B/C.csv` có cùng tập `image_id` | Khớp 100% (`8,260` ID) | PASS |
| 3 | Nhãn `kl_grade` nằm trong `{0, 1, 2, 3, 4}` | `{0, 1, 2, 3, 4}`, 0 nhãn ngoài miền | PASS |
| 4 | `split` chỉ gồm `train`, `validation`, `test` | Đúng 3 giá trị hợp lệ | PASS |
| 5 | Không có ID bị thiếu hoặc trùng | `0` thiếu / `0` trùng | PASS |
| 6 | Không có `NaN` hoặc `Inf` trong ma trận đặc trưng | `0` NaN / `0` Inf ở cả A, B, C | PASS |
| 7 | Không đưa cột phi đặc trưng vào `X` | Đúng `1,772` cột số (`hog_*`, `glcm_*`); 0 cột metadata | PASS |
| 8 | Ghép nhãn & split theo `image_id` (không theo thứ tự dòng) | `merge(..., on="image_id", validate="one_to_one")` khớp 100% | PASS |
| 9 | Đối chiếu số lượng với `manifest.csv` và `split.csv` | `5,778` train / `826` validation / `1,656` test (`8,260` tổng) | PASS |
| 10 | Không rò rỉ bệnh nhân (`patient_id`) giữa các tập | `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` | PASS |

**Kiểm tra giá trị bất thường của đặc trưng (đặc biệt cho Gaussian Naive Bayes):**

| Nhánh | Số cột hằng số (`std = 0`) | Số cột `std < 1e-6` | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|---:|---:|
| A (Ảnh gốc) | 0 | 0 | 0.0000 | 1.0031 | 0.1387 | 0.1029 |
| B (CLAHE) | 0 | 0 | 0.0000 | 2.1594 | 0.1446 | 0.0950 |
| C (CLAHE + Bilateral) | 0 | 0 | 0.0000 | 1.4714 | 0.1337 | 0.1093 |

*Ghi chú:* Các giá trị lớn nhất (`1.0031`, `2.1594`, `1.4714`) đến từ đặc trưng `glcm_contrast_d2` (độ tương phản mức xám lượng tử 16 mức — tăng mạnh ở nhánh B sau CLAHE và giảm xuống sau lọc Bilateral ở nhánh C), trong khi toàn bộ 1,764 đặc trưng HOG đều nằm trong `[0, 0.763]`. Không có đặc trưng bị sụp phương sai (`zero_var = 0`).

---

## 2. Phương pháp Chia Dữ liệu & Quy tắc Chống Rò rỉ

- Giữ nguyên phân chia chuẩn theo bệnh nhân (`patient_id`) trong `data/metadata/split.csv` cho toàn bộ 12 mô hình:

| Tập (`split`) | Số ảnh | Tỷ lệ (%) | Số bệnh nhân | KL-0 | KL-1 | KL-2 | KL-3 | KL-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 5,778 | 69.95% | 2,889 | 2,286 | 1,046 | 1,516 | 757 | 173 |
| `validation` | 826 | 10.00% | 413 | 328 | 153 | 212 | 106 | 27 |
| `test` | 1,656 | 20.05% | 828 | 639 | 296 | 447 | 223 | 51 |
| **Tổng cộng** | **8,260** | **100.00%** | **4,130** | **3,253** | **1,495** | **2,175** | **1,086** | **251** |

- **Mất cân bằng lớp:** `KL-0` chiếm **39.38%** trong khi `KL-4` chỉ chiếm **3.04%** (tỷ lệ `12.96 : 1`). Vì vậy không sử dụng Accuracy làm tiêu chí chọn mô hình chính.
- **Chống rò rỉ dữ liệu:**
  - `StandardScaler` được đặt bên trong `sklearn.pipeline.Pipeline` và chỉ `fit` trên tập `train` khi chọn mô hình (hoặc trên `train + validation` khi huấn luyện lại mô hình cuối cùng).
  - Tập `validation` chỉ dùng để lựa chọn siêu tham số và mô hình tốt nhất.
  - Tập `test` **không** được đụng đến trong toàn bộ quá trình tinh chỉnh và chọn mô hình; chỉ đánh giá **đúng 1 lần** sau khi đã khóa cấu hình tối ưu.
  - Cố định `random_state = 42` ở các thuật toán hỗ trợ (`LogisticRegression`, `DecisionTreeClassifier`).
  - Quy tắc chọn mô hình: ưu tiên **Macro-F1** cao nhất trên Validation; nếu hòa điểm, ưu tiên **QWK** cao hơn, sau đó **MAE (KL)** thấp hơn và **Accuracy** cao hơn.

---

## 3. Mô tả 4 Thuật toán & Siêu tham số Thử nghiệm

Tổng cộng **60 cấu hình** (`20 cấu hình × 3 nhánh ảnh`) đã được huấn luyện trên Train và đánh giá trên Validation (chi tiết từng dòng xem `results/hyperparameter_results.csv`):

| Thuật toán | Chuẩn hóa (`StandardScaler`) | Lưới siêu tham số thử nghiệm | Số cấu hình / nhánh | Ghi chú kỹ thuật |
|---|---|---|---:|---|
| **Logistic Regression** | Có (fit trên Train) | `C ∈ {0.1, 1.0, 10.0}`, `solver="lbfgs"`, `max_iter=5000`, `random_state=42` | 3 | Phân loại đa lớp multinomial; ghi nhận **0 cảnh báo hội tụ** (hội tụ sau `465–1,581` vòng lặp) |
| **K-Nearest Neighbors (KNN)** | Có (fit trên Train) | `n_neighbors ∈ {3, 7, 15}`, `metric ∈ {"euclidean", "cosine"}` | 6 | Có cơ chế bảo vệ `k = min(k, n_train)`; so sánh trực tiếp khoảng cách Euclidean và Cosine trên không gian 1,772 chiều |
| **Decision Tree** | Không | `max_depth ∈ {5, 10, 20}`, `min_samples_leaf ∈ {1, 2, 5}`, `random_state=42` | 9 | Tiêu chí phân chia mặc định Gini |
| **Gaussian Naive Bayes** | Không | `var_smoothing ∈ {1e-9, 1e-7}` | 2 | Giả định phân phối chuẩn độc lập điều kiện trên từng đặc trưng |

---

## 4. Bảng Kết quả 12 Thí nghiệm trên Validation

Dữ liệu khớp 100% với `results/validation_results.csv` (12 dòng, đánh giá trên `n = 826` ảnh Validation):

| Nhánh ảnh | Thuật toán | Siêu tham số tốt nhất | Accuracy | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 | QWK | MAE (KL) | Train (s) | Predict (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A (Ảnh gốc)** | **Logistic Regression** | `C=0.1, lbfgs` | **0.4891** | **0.4990** | **0.4665** | **0.4793** | **0.4809** | **0.5832** | **0.7167** | 19.52 | 0.010 |
| A (Ảnh gốc) | KNN | `k=7, cosine` | 0.4407 | 0.4757 | 0.3072 | 0.3208 | 0.3953 | 0.3636 | 0.9044 | 0.27 | 0.504 |
| A (Ảnh gốc) | Decision Tree | `depth=20, leaf=5` | 0.3608 | 0.3683 | 0.3130 | 0.3314 | 0.3621 | 0.2748 | 1.0121 | 21.78 | 0.002 |
| A (Ảnh gốc) | Gaussian Naive Bayes | `var_smoothing=1e-9` | 0.3826 | 0.3521 | 0.4114 | 0.3626 | 0.3812 | 0.3987 | 0.9492 | 0.23 | 0.097 |
| B (CLAHE) | Logistic Regression | `C=0.1, lbfgs` | 0.4661 | 0.4480 | 0.4561 | 0.4515 | 0.4631 | 0.5758 | 0.7409 | 24.87 | 0.009 |
| B (CLAHE) | KNN | `k=3, cosine` | 0.4019 | 0.4272 | 0.3059 | 0.3202 | 0.3541 | 0.2598 | 1.0024 | 0.34 | 0.533 |
| B (CLAHE) | Decision Tree | `depth=10, leaf=5` | 0.3511 | 0.3573 | 0.3065 | 0.3233 | 0.3398 | 0.2629 | 1.0363 | 18.57 | 0.003 |
| B (CLAHE) | Gaussian Naive Bayes | `var_smoothing=1e-9` | 0.3862 | 0.3484 | 0.4271 | 0.3647 | 0.3876 | 0.4604 | 0.9116 | 0.32 | 0.084 |
| C (CLAHE + Bilateral) | Logistic Regression | `C=0.1, lbfgs` | 0.4528 | 0.4551 | 0.4563 | 0.4544 | 0.4485 | 0.5448 | 0.7663 | 96.91 | 0.042 |
| C (CLAHE + Bilateral) | KNN | `k=15, cosine` | 0.4552 | 0.5110 | 0.3455 | 0.3620 | 0.3934 | 0.3475 | 0.9177 | 0.29 | 0.344 |
| C (CLAHE + Bilateral) | Decision Tree | `depth=20, leaf=5` | 0.3644 | 0.3210 | 0.2898 | 0.2989 | 0.3645 | 0.3017 | 0.9867 | 23.06 | 0.003 |
| C (CLAHE + Bilateral) | Gaussian Naive Bayes | `var_smoothing=1e-9` | 0.3910 | 0.3461 | 0.4117 | 0.3587 | 0.3915 | 0.4295 | 0.9346 | 0.23 | 0.070 |

*(Lưu ý: Với Gaussian Naive Bayes, `var_smoothing=1e-9` và `1e-7` cho kết quả giống hệt nhau trên cả 3 nhánh vì phương sai lớn nhất của đặc trưng `~0.01`, nên độ nhiễu cộng thêm `1e-9` đến `1e-7` không làm thay đổi phân lớp; theo thứ tự lưới thử nghiệm, `1e-9` được ghi nhận.)*

### Biểu đồ so sánh trên Validation
![So sánh Macro-F1 của 12 mô hình](../results/figures/macro_f1_comparison.png)
![So sánh Accuracy của 12 mô hình](../results/figures/accuracy_comparison.png)
![So sánh QWK của 12 mô hình](../results/figures/qwk_comparison.png)

---

## 5. So sánh 3 Nhánh Ảnh (A / B / C) và 4 Thuật toán

### 5.1. So sánh trung bình theo thuật toán trên Validation
| Thuật toán | Accuracy TB | Macro-F1 TB | QWK TB | MAE (KL) TB |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **0.4693** | **0.4617** | **0.5680** | **0.7413** |
| Gaussian Naive Bayes | 0.3866 | 0.3620 | 0.4295 | 0.9318 |
| KNN | 0.4326 | 0.3343 | 0.3236 | 0.9415 |
| Decision Tree | 0.3588 | 0.3179 | 0.2798 | 1.0117 |

**Nhận xét dựa trên bằng chứng thực nghiệm:**
1. **Logistic Regression vượt trội tuyệt đối** ở cả 3 nhánh ảnh trên mọi chỉ số chính (Macro-F1 từ `0.4515` đến `0.4793`, QWK từ `0.5448` đến `0.5832`, MAE `0.7167`–`0.7663`). Hơn nữa, trên cả 3 nhánh, mức điều chuẩn L2 mạnh hơn (`C = 0.1`) luôn cho kết quả tốt hơn rõ rệt so với `C = 1.0` và `C = 10.0` (ví dụ nhánh A: Macro-F1 giảm đều từ `0.4793` → `0.4389` → `0.4130`), cho thấy bài toán có số chiều lớn (`1,772` đặc trưng trên `5,778` mẫu train) nên cần điều chuẩn mạnh để tránh quá khớp.
2. **Tại sao không được chọn mô hình theo Accuracy:** KNN đạt Accuracy trung bình `0.4326` (cao thứ hai, thậm chí cao hơn Gaussian NB `0.3866` tới `+4.6` điểm phần trăm), nhưng **Macro-F1 trung bình của KNN (`0.3343`) và QWK (`0.3236`) lại thấp hơn đáng kể so với Gaussian NB (`Macro-F1 = 0.3620`, `QWK = 0.4295`)**. Lý do là KNN dự đoán thiên lệch mạnh về lớp đa số `KL-0` (ví dụ trên nhánh A, Recall `KL-0 = 78.7%` nhưng Recall `KL-1 = 14.4%`, `KL-3 = 16.0%`, `KL-4 = 14.8%`).
3. **Khoảng cách Cosine vượt trội Euclidean cho KNN:** Ở cả 3 nhánh, `metric="cosine"` cho Macro-F1 cao hơn `metric="euclidean"` từ `+0.081` đến `+0.099` (A: `0.3208` vs `0.2398`; B: `0.3202` vs `0.2215`; C: `0.3620` vs `0.2773`), phù hợp với bản chất so sánh hướng vector của đặc trưng HOG nhiều chiều.
4. **Decision Tree đạt kết quả thấp nhất** (`Macro-F1 TB = 0.3179`, `QWK TB = 0.2798`) do cây đơn lẻ phân chia theo từng trục đặc trưng riêng lẻ dễ bị quá khớp trên `1,772` đặc trưng gradient mật độ cao.

### 5.2. So sánh trung bình theo nhánh ảnh trên Validation
| Nhánh ảnh | Mô tả thực tế | Accuracy TB | Macro-F1 TB | QWK TB | MAE (KL) TB | Tốt nhất trong nhánh |
|---|---|---:|---:|---:|---:|---|
| **A** | Ảnh xám gốc (`224×224`) | **0.4183** | **0.3735** | 0.4051 | **0.8956** | Logistic Regression (`Macro-F1 = 0.4793`) |
| B | CLAHE (`224×224`) | 0.4013 | 0.3649 | 0.3897 | 0.9228 | Logistic Regression (`Macro-F1 = 0.4515`) |
| C | CLAHE + Bilateral (`224×224`, chưa cắt ROI) | 0.4159 | 0.3685 | **0.4059** | 0.9013 | Logistic Regression (`Macro-F1 = 0.4544`) |

**Ảnh hưởng của xử lý ảnh (có trường hợp làm giảm kết quả hay không?):**
- **Có — xử lý ảnh làm giảm kết quả ở mô hình mạnh nhất (Logistic Regression) và Decision Tree:**
  - So với **ảnh gốc A**, áp dụng **CLAHE (B)** làm giảm Macro-F1 của Logistic Regression từ `0.4793` xuống `0.4515` (`-0.0278`), QWK giảm từ `0.5832` xuống `0.5758`, đồng thời làm giảm KNN (QWK `0.3636 → 0.2598`) và Decision Tree (`Macro-F1 0.3314 → 0.3233`). Một cách giải thích phù hợp với đặc trưng đã đo là: HOG đã tự thực hiện chuẩn hóa độ tương phản cục bộ trên từng khối `2×2` bằng chuẩn `L2-Hys`, trong khi CLAHE làm tăng mạnh nhiễu hạt cục bộ trong ảnh X-quang (thể hiện qua `glcm_contrast_d2` cực đại tăng từ `1.0031` ở A lên `2.1594` ở B).
  - Thêm **lọc nhiễu Bilateral (C)** giúp khử bớt nhiễu do CLAHE tạo ra (cực đại giảm xuống `1.4714`), giúp **KNN cải thiện rõ rệt** (`Macro-F1` tăng từ `0.3208` ở A và `0.3202` ở B lên `0.3620` ở C) và giúp Logistic Regression nhích nhẹ so với B (`0.4515 → 0.4544`), nhưng vẫn thấp hơn ảnh gốc A (`0.4793`, QWK `0.5448` so với `0.5832`) và làm Decision Tree giảm xuống thấp nhất (`0.2989`) do làm mờ bớt biên sắc mảnh quanh gai xương/khe khớp.
- **Trường hợp xử lý ảnh cải thiện kết quả:** Với **Gaussian Naive Bayes**, nhánh B (CLAHE) tăng QWK rõ rệt từ `0.3987` (A) lên `0.4604` (B) và đạt Macro-F1 cao nhất của GNB (`0.3647`). Như vậy, tác động của tiền xử lý phụ thuộc vào thuật toán, không mang lại lợi ích đồng nhất.

---

## 6. Phân tích Mô hình Tốt nhất & Đánh giá Cuối cùng trên Tập Test

### 6.1. Cấu hình đã khóa từ Validation
- **Nhánh ảnh:** `A` (Ảnh xám gốc `224×224`)
- **Thuật toán:** `Logistic Regression` (`Pipeline([StandardScaler(), LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, random_state=42)])`)
- **Không đồng hạng:** Duy nhất 1 cấu hình đứng đầu trên Validation (`Macro-F1 = 0.4793`, cách mô hình đứng thứ hai là `C | Logistic Regression` tới `+0.0249` Macro-F1 và `+0.0384` QWK).
- **Quy trình đánh giá Test:** Huấn luyện lại trên `Train + Validation` (`6,604` ảnh, `3,302` bệnh nhân, `0` cảnh báo hội tụ, thời gian huấn luyện `229.15s`), sau đó dự đoán **đúng 1 lần** trên tập `Test` (`1,656` ảnh, `828` bệnh nhân độc lập hoàn toàn, thời gian dự đoán `0.071s`).
- **Lưu & xác minh tải lại mô hình:** Đã lưu tại `models/best_model.joblib` (`78.9 KB`) cùng `models/best_model_metadata.json`; tải lại bằng `joblib.load` và dự đoán trên tập Test cho kết quả **khớp tuyệt đối 100%** từng mẫu với `results/test_predictions.csv`.

### 6.2. Đối chiếu kết quả Validation và Test cuối cùng
| Chỉ số | Validation (`n = 826`) | Test cuối cùng (`n = 1,656`) | Chênh lệch (Test − Val) |
|---|---:|---:|---:|
| Accuracy | 0.4891 | **0.4903** | +0.0012 |
| Macro Precision | 0.4990 | 0.4725 | -0.0265 |
| Macro Recall | 0.4665 | 0.4393 | -0.0271 |
| **Macro-F1** | **0.4793** | **0.4503** | -0.0290 |
| Weighted-F1 | 0.4809 | 0.4772 | -0.0036 |
| **QWK** | **0.5832** | **0.6055** | +0.0223 |
| **MAE (KL)** | 0.7167 | **0.6993** | -0.0174 |

*Nhận xét:* Mô hình khái quát hóa ổn định từ Validation sang Test: **Accuracy** (`0.4903`), **QWK** (`0.6055`, tăng `+0.0223`), và **MAE** (`0.6993`, giảm `-0.0174`) đều giữ vững hoặc cải thiện nhờ thêm dữ liệu Validation khi huấn luyện lại. Macro-F1 trên Test (`0.4503`) giảm nhẹ `-0.0290` chủ yếu do hai lớp ít mẫu/nhạy cảm là `KL-1` (`F1: 0.2717 → 0.1758`) và `KL-4` (`F1: 0.6939 → 0.5349`, chỉ có `27` ảnh ở Val và `51` ảnh ở Test).

### 6.3. Hiệu năng theo từng lớp KL trên tập Test (`n = 1,656`)
| Lớp KL | Mô tả lâm sàng | Support (Test) | Precision | Recall | F1-score | Dự đoán đúng | Nhầm phổ biến nhất |
|---|---|---:|---:|---:|---:|---:|---|
| **KL-0** | Normal | 639 | 0.6048 | **0.7089** | **0.6527** | 453 | KL-1 (88), KL-2 (80) |
| **KL-1** | Doubtful | 296 | **0.2083** | **0.1520** | **0.1758** | 45 | **KL-0 (161 / 54.4%)**, KL-2 (77 / 26.0%) |
| **KL-2** | Minimal | 447 | 0.4379 | 0.4183 | 0.4279 | 187 | KL-0 (120 / 26.8%), KL-3 (76 / 17.0%) |
| **KL-3** | Moderate | 223 | 0.4541 | 0.4664 | 0.4602 | 104 | KL-2 (77 / 34.5%), KL-1 (21 / 9.4%) |
| **KL-4** | Severe | 51 | **0.6571** | 0.4510 | **0.5349** | 23 | KL-3 (20 / 39.2%), KL-2 (6 / 11.8%) |

**Phân bố sai số thứ bậc (`|y_true - y_pred|`) trên tập Test (`1,656` ảnh):**
- Đúng tuyệt đối (`|err| = 0`): **812** ảnh (**49.03%**).
- Lệch đúng 1 bậc KL (`|err| = 1`): **567** ảnh (**34.24%**).
- **Tổng sai lệch trong phạm vi ±1 bậc KL (`|err| ≤ 1`): 1,379 / 1,656 ảnh (83.27%).**
- Lệch 2 bậc (`|err| = 2`): **242** ảnh (**14.61%**).
- Lệch 3 bậc (`|err| = 3`): **33** ảnh (**1.99%**).
- Lệch cực đoan 4 bậc (`|err| = 4`): chỉ **2** ảnh (**0.12%**) — gồm 1 ảnh `KL-0` bị dự đoán `KL-4` và 1 ảnh `KL-4` bị dự đoán `KL-0`.

### Confusion Matrix & Biểu đồ theo từng lớp KL
![Validation Confusion Matrix — Best Model](../results/figures/best_model_confusion_matrix_val.png)
![Final Test Confusion Matrix — Best Model](../results/figures/best_model_confusion_matrix_test.png)
![Precision / Recall / F1 theo từng lớp KL trên Test](../results/figures/per_class_metrics_test.png)

### 6.4. Nhận xét về lớp KL dễ và khó phân loại
- **Lớp dễ phân loại nhất:**
  - **KL-0 (Normal)** đạt `F1 = 0.6527` (`Recall = 70.9%`) do cấu trúc khe khớp rõ ràng, đều đặn và chiếm tỷ lệ mẫu lớn nhất (`39.4%`).
  - **KL-4 (Severe)** có `Precision = 0.6571` (cao nhất trong 5 lớp) và `F1 = 0.5349` trên Test (`0.6939` trên Validation) nhờ biến dạng khớp và hẹp khe khớp nghiêm trọng rất đặc trưng về biên hình học (HOG); tuy nhiên `Recall = 45.1%` do số mẫu ít (`173` train, `27` val, `51` test), khiến `39.2%` mẫu `KL-4` bị đẩy sang lớp kề `KL-3`.
- **Lớp khó phân loại nhất:**
  - **KL-1 (Doubtful)** có `F1 = 0.1758` trên Test (`0.2717` trên Validation) — thấp nhất xa so với mọi lớp khác. Có tới **54.4%** ảnh `KL-1` bị dự đoán thành `KL-0` và **26.0%** thành `KL-2` (tổng **80.4%** rơi vào 2 lớp kề sát). Điều này phản ánh đúng bản chất mơ hồ về mặt hình ảnh học của bậc KL-1 ("nghi ngờ gai xương nhỏ, hẹp khe khớp chưa rõ ràng"), nơi đặc trưng thủ công HOG + GLCM trên toàn ảnh khó tách ranh giới tinh tế với `KL-0` và `KL-2`.

---

## 7. Thí nghiệm Bổ sung Tách biệt: Thử nghiệm `class_weight="balanced"` (Chỉ trên Validation)

Để khảo sát tác động của mất cân bằng lớp mà **không** làm ảnh hưởng tới 12 thí nghiệm chuẩn hay quy trình chọn mô hình cho tập Test, chúng tôi chạy một thí nghiệm tách biệt trên Validation (lưu tại `results/supplementary_class_weight.csv`):

| Nhánh | Mô hình (Bổ sung — Validation only) | Tham số | Accuracy | Macro-F1 | QWK | MAE (KL) | So với bản không trọng số (Macro-F1) |
|---|---|---|---:|---:|---:|---:|---:|
| A | Logistic Regression (`balanced`) | `C=0.1` | 0.4746 | **0.4891** | **0.6035** | **0.7046** | **+0.0099** (`0.4793 → 0.4891`) |
| C | Logistic Regression (`balanced`) | `C=0.1` | 0.4334 | 0.4539 | 0.5412 | 0.7797 | -0.0005 (`0.4544 → 0.4539`) |
| B | Logistic Regression (`balanced`) | `C=0.1` | 0.4346 | 0.4385 | 0.5452 | 0.7857 | -0.0130 (`0.4515 → 0.4385`) |
| C | Decision Tree (`balanced`) | `depth=10, leaf=5` | 0.3680 | 0.3579 | 0.4099 | 0.9492 | +0.0591 (`0.2989 → 0.3579`) |
| A | Decision Tree (`balanced`) | `depth=10, leaf=5` | 0.3717 | 0.3556 | 0.3612 | 0.9697 | +0.0242 (`0.3314 → 0.3556`) |

*Nhận xét:* Trên nhánh A, `class_weight="balanced"` giúp cải thiện Macro-F1 Validation của Logistic Regression từ `0.4793` lên `0.4891` và QWK từ `0.5832` lên `0.6035` (đổi lại Accuracy giảm nhẹ từ `0.4891` xuống `0.4746`). Đây là hướng cải thiện tiềm năng cho các nghiên cứu tiếp theo, nhưng **không** được dùng để thay đổi mô hình đã khóa trên Test trong nghiên cứu này.

---

## 8. Những Hạn chế của Thực nghiệm & Hướng Phát triển

1. **Nhánh C chưa thực sự cắt vùng ROI khe khớp:** Do tuân thủ nguyên bản code bàn giao của Khiêm (`khiem_xu_ly_anh.py`) và Ân (`03_An_TrichDacTrung.ipynb`), nhánh C trong bộ thí nghiệm này là ảnh toàn khung `224×224` sau `CLAHE + Bilateral`, chưa cắt theo khung ROI `156×78` trong `roi.csv`. Do đó thực nghiệm hiện tại **chưa đánh giá được tác động thực sự của việc cắt ROI quanh khe khớp** — đây là bước mở rộng trực tiếp và quan trọng nhất tiếp theo.
2. **Giới hạn của đặc trưng thủ công (HOG + GLCM) và mô hình tuyến tính/cổ điển:** Đặc trưng HOG toàn ảnh ở kích thước `128×128` vẫn mang nhiều thông tin nền/xương ngoài vùng khe khớp, dẫn đến `KL-1` rất khó phân tách (`F1 = 0.1758`) và Accuracy dừng ở mức ~`49%`.
3. **Không tận dụng trực tiếp tính thứ bậc (Ordinal) trong hàm mất mát:** Cả 4 thuật toán được huấn luyện như bài toán phân loại đa lớp danh nghĩa (`nominal multi-class`), chưa tối ưu trực tiếp khoảng cách thứ bậc giữa các cấp KL `0 < 1 < 2 < 3 < 4` (ví dụ Ordinal Regression, CORAL loss hoặc QWK-aligned thresholds).
4. **Mất cân bằng lớp mạnh (`KL-0 : KL-4 ≈ 13 : 1`):** Số lượng mẫu `KL-4` ở Validation (`27` ảnh) và Test (`51` ảnh) nhỏ nên độ biến động của Recall/F1 trên lớp `KL-4` giữa Val và Test tương đối lớn (`0.6939` vs `0.5349`).
5. **Không gian siêu tham số tập trung vào lưới chuẩn:** Với Logistic Regression, giá trị tốt nhất nằm ở biên dưới `C = 0.1` trên cả 3 nhánh; khảo sát thêm các giá trị điều chuẩn mạnh hơn (`C ∈ {0.01, 0.03}`) hoặc giảm chiều PCA / SVM RBF / Random Forest / CNN có thể cải thiện thêm hiệu năng trong giai đoạn tiếp theo.
