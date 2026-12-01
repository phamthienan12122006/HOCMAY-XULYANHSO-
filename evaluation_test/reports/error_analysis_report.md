# Báo cáo Phân tích Lỗi Dự đoán trên Tập Test (`n = 1,656`, `844` ca sai)

> **Tài liệu đi kèm:** [test_evaluation_report.md](test_evaluation_report.md), [misclassified_samples.csv](../results/misclassified_samples.csv), [error_analysis.png](../figures/error_analysis.png), [misclassified_gallery.png](../figures/misclassified_gallery.png), [preprocessing_comparison_errors.png](../figures/preprocessing_comparison_errors.png).
> **Mô hình đánh giá:** Nhánh **A** (Ảnh xám gốc `224×224`, đặc trưng HOG + GLCM `1,772` chiều) | **Logistic Regression** (`StandardScaler`, `C = 0.1`, `solver = "lbfgs"`, `random_state = 42`), khóa từ Validation.

---

## 1. Tổng quan Định lượng trên 844 Trường hợp Dự đoán Sai

Trong **1,656** ảnh thuộc tập Test (`828` bệnh nhân độc lập), mô hình dự đoán đúng **812 ảnh (`49.03%`)** và dự đoán sai **844 ảnh (`50.97%`)**. Toàn bộ 844 ca sai (kèm đường dẫn ảnh, xác suất dự đoán 5 lớp, chỉ số chất lượng ảnh và tọa độ ROI) được lưu tại `evaluation_test/results/misclassified_samples.csv`.

### 1.1. Phân bố độ lớn và hướng lệch sai số
| Loại sai số | Số ảnh | Tỷ lệ trên Test (`n=1,656`) | Tỷ lệ trên nhóm sai (`n=844`) | Nhận xét |
|---|---:|---:|---:|---|
| Đúng tuyệt đối (`err = 0`) | 812 | 49.03% | — | Tập trung mạnh ở `KL-0` (`453`) và `KL-2` (`187`) |
| Lệch `-1` bậc (`y_pred = y_true - 1`) | 319 | 19.26% | 37.80% | Phổ biến nhất (`KL-1→0`: 161, `KL-3→2`: 77, `KL-2→1`: 61, `KL-4→3`: 20) |
| Lệch `+1` bậc (`y_pred = y_true + 1`) | 248 | 14.98% | 29.38% | Gồm `KL-0→1` (88), `KL-1→2` (77), `KL-2→3` (76), `KL-3→4` (7) |
| Lệch `-2` bậc | 147 | 8.88% | 17.42% | Chủ yếu `KL-2→0` (`120` ca), `KL-3→1` (`21`), `KL-4→2` (`6`) |
| Lệch `+2` bậc | 95 | 5.74% | 11.26% | Chủ yếu `KL-0→2` (`80`), `KL-1→3` (`12`), `KL-2→4` (`3`) |
| Lệch `-3` bậc | 15 | 0.91% | 1.78% | `KL-3→0` (`14`), `KL-4→1` (`1`) |
| Lệch `+3` bậc | 18 | 1.09% | 2.13% | `KL-0→3` (`17`), `KL-1→4` (`1`) |
| Lệch `-4` bậc / `+4` bậc | 1 / 1 | 0.12% | 0.24% | Đúng 2 ca cực đoan: `9519310L` (`4→0`) và `9263153L` (`0→4`) |
| **Tổng lệch thấp (`y_pred < y_true`)** | **482** | **29.11%** | **57.11%** | **Xu hướng chủ đạo (mean signed error = `-0.1002`)** |
| **Tổng lệch cao (`y_pred > y_true`)** | **362** | **21.86%** | **42.89%** | Thấp hơn đáng kể so với lệch thấp |

![Phân tích cấu trúc lỗi dự đoán](../figures/error_analysis.png)

### 1.2. Đối chiếu chất lượng ảnh và độ tin cậy giữa nhóm Đúng và nhóm Sai
| Chỉ số đo trực tiếp trên tập Test | Nhóm dự đoán Đúng (`n = 812`) | Nhóm dự đoán Sai (`n = 844`) | Ý nghĩa rút ra |
|---|---:|---:|---|
| Độ tin cậy dự đoán trung bình (`max P`) | **0.7413** | **0.6773** | Mô hình vẫn khá tự tin khi dự đoán sai (`conf` trung bình `0.68`) |
| Độ tương phản trung bình (`std_intensity`) | 38.00 | 38.63 | Không khác biệt rõ ở mức trung bình toàn tập |
| Độ nét trung bình (`Laplacian var`) | 57.11 | 56.72 | Không khác biệt rõ ở mức trung bình toàn tập |
| Số ảnh tương phản rất thấp (`std < 15`) | 12 (`1.48%`) | 12 (`1.42%`) | Tỷ lệ ngang nhau giữa đúng và sai |
| Số ảnh tương phản thấp (`std < 20`) | 44 (`5.42%`) | 50 (`5.92%`) | Chênh lệch không đáng kể (`+0.5%`) |
| Số ảnh mờ (`Laplacian var < 20`) | 182 (`22.41%`) | 193 (`22.87%`) | Chênh lệch không đáng kể (`+0.46%`) |
| Tỷ lệ ROI thành công bằng `profile` (`roi.csv`) | 812 / 812 (`100%`) | 844 / 844 (`100%`) | Không có ảnh `fallback_giua` nào trong tập Test |

**Kết luận định lượng quan trọng:** Ở quy mô toàn bộ 1,656 ảnh, ảnh mờ hoặc tương phản thấp **không phải nguyên nhân chính duy nhất** gây lỗi đồng loạt (tỷ lệ xuất hiện gần như bằng nhau ở nhóm đúng và nhóm sai). Nguyên nhân chi phối ở quy mô lớn là **sự chồng lấp hình thái giữa các bậc KL liền kề** (`67.18%` tổng lỗi là `|err| = 1`), **mất cân bằng lớp** (`KL-0` gấp `12.53×` `KL-4`, gây `57.11%` lỗi lệch thấp) và **hạn chế của HOG + GLCM trên toàn ảnh**. Tuy nhiên, như phân tích trực quan bên dưới cho thấy, **chất lượng phơi sáng cực đoan** và **dị vật kim loại** là yếu tố kích hoạt rất rõ ở một số ca lỗi nặng (`|err| ≥ 2–4`).

---

## 2. Phân tích Trực quan 8 Trường hợp Dự đoán Sai Tiêu biểu

8 trường hợp tiêu biểu dưới đây đã được **mở và quan sát trực tiếp** trên ảnh gốc (`data/raw/`), đồng thời đối chiếu với ảnh sau CLAHE (`xu_ly_anh/B`), ảnh sau CLAHE + Bilateral (`xu_ly_anh/C`), và khung tọa độ ROI (`roi.csv`). Mỗi trường hợp được tách bạch chặt chẽ thành 3 phần: **(1) Quan sát trực tiếp từ ảnh**, **(2) Giả thuyết giải thích lỗi**, và **(3) Những điều chưa thể kết luận**.

![Bộ sưu tập 8 ca sai tiêu biểu](../figures/misclassified_gallery.png)
![So sánh tiền xử lý A/B/C và ROI ở 5 ca sai tiêu biểu](../figures/preprocessing_comparison_errors.png)

### Ca 1: `9519310L` — `KL-4 → KL-0` (Lệch cực đoan 4 bậc | `P(KL-0)=0.859`, `P(KL-4)=0.001`)
- **Chỉ số ảnh:** `mean = 192.7`, `std = 39.4`, `Laplacian var = 15.6`, `roi_y = 116` (chạm biên dưới khung ROI). Thẻ chi tiết: [9519310L.png](../error_examples/9519310L.png).
- **Quan sát trực tiếp từ ảnh:** Nửa trên và bên phải đầu dưới xương đùi bị phơi sáng trắng xóa, độ nét biên xương thấp (`lap = 15.6`). Đường khe khớp nằm lệch thấp xuống phía dưới khung hình (`roi_y = 116`). Khoang khớp bên phải (ngoài) hẹp gần sát xương, trong khi khoang khớp bên trái (trong) vẫn hiện rõ một khoảng tối tương đối rộng; sát mép trái có viền tối dọc nhẹ.
- **Giả thuyết giải thích lỗi:** Do HOG tính trên lưới `16×16` cố định theo tọa độ pixel, sự dịch chuyển xuống dưới của khe khớp làm lệch vị trí đặc trưng so với mẫu học `KL-4`; đồng thời vùng khe tối còn mở ở một bên kết hợp nền xương đùi trắng phẳng khiến bộ phân loại tuyến tính nhầm thành hình thái `KL-0`.
- **Những điều chưa thể kết luận:** Không thể kết luận nguyên nhân phơi sáng trắng là do liều tia lúc chụp hay quá trình chuyển đổi 8-bit PNG, và không kết luận lại độ nặng lâm sàng khi không có hồ sơ DICOM/bác sĩ chuyên khoa.

### Ca 2: `9263153L` — `KL-0 → KL-4` (Lệch cực đoan 4 bậc | `P(KL-4)=0.856`, `P(KL-0)=0.063`)
- **Chỉ số ảnh:** `mean = 171.4`, `std = 74.9`, `Laplacian var = 18.4`, `roi_y = 75`. Thẻ chi tiết: [9263153L.png](../error_examples/9263153L.png).
- **Quan sát trực tiếp từ ảnh:** Hai viền ngoài trái/phải của ảnh rất đen, tạo độ chênh sáng toàn cục cực lớn (`std = 74.9`), trong khi trung tâm lồi cầu đùi bị cháy sáng gần trắng (bão hòa gần 255) và mất vân xương mịn (`lap = 18.4`). Nhìn trực quan, khe khớp bên trái trông hẹp hơn rõ rệt so với bên phải và tư thế xương có độ nghiêng nhẹ.
- **Giả thuyết giải thích lỗi:** Độ tương phản biên đen – xương cháy sáng quá gắt tạo các giá trị gradient HOG biên lớn bất thường và làm lệch thống kê GLCM, đồng thời khe khớp một bên trông hẹp kéo mô hình tuyến tính sang cực `KL-4`.
- **Những điều chưa thể kết luận:** Không thể khẳng định khoảng hẹp quan sát ở một bên là do góc chiếu tia/tư thế chụp hay tổn thương thực thể, và **không** khẳng định nhãn `KL-0` trong dataset là sai.

### Ca 3: `9169499L` — `KL-0 → KL-3` (Lệch nặng 3 bậc + Quá sáng cực đoan | `P(KL-3)=0.815`, `P(KL-0)=0.097`)
- **Chỉ số ảnh:** `mean = 238.2`, `std = 15.7`, `Laplacian var = 4.3`, `roi_y = 87`. Thẻ chi tiết: [9169499L.png](../error_examples/9169499L.png).
- **Quan sát trực tiếp từ ảnh:** Toàn bộ ảnh bị **quá sáng cực đoan gần trắng xóa** (`mean = 238.2/255`), gần như không còn vân xương bè hay ranh giới xương dưới sụn; chỉ còn thấy rất mờ đường biên khe khớp (`Laplacian var = 4.3`). Quan sát trên hình so sánh A/B/C cho thấy ngay cả CLAHE (`B`) cũng chỉ khôi phục được đường viền tổng quát chứ không tái tạo được chi tiết ở vùng đã bão hòa trắng.
- **Giả thuyết giải thích lỗi:** Mất hầu hết cấu trúc biên cục bộ đẩy vector HOG + GLCM rơi hoàn toàn ra ngoài vùng phân bố của `KL-0`, khiến siêu phẳng tuyến tính ngoại suy sai sang `KL-3` với xác suất `0.815`.
- **Những điều chưa thể kết luận:** Không thể xác định lỗi quá sáng xảy ra ở khâu chụp X-quang gốc hay khâu nén cửa sổ mức xám khi tạo ảnh PNG.

### Ca 4: `9018389L` — `KL-3 → KL-0` (Lệch nặng 3 bậc dù ảnh nét | `P(KL-0)=0.958`, `P(KL-3)=0.007`)
- **Chỉ số ảnh:** `mean = 136.8`, `std = 33.2`, `Laplacian var = 89.9`, `roi_y = 116`. Thẻ chi tiết: [9018389L.png](../error_examples/9018389L.png).
- **Quan sát trực tiếp từ ảnh:** Ảnh sắc nét, phơi sáng rất tốt (`lap = 89.9, std = 33.2`). Khe khớp nằm lệch rõ xuống phần dưới khung hình (`roi_y = 116`). Khoang khớp bên trái hẹp hơn đáng kể kèm viền xương hơi nhọn ở mép ngoài, nhưng khoang khớp bên phải vẫn mở rất rõ và tổng thể đầu xương chưa biến dạng nặng.
- **Giả thuyết giải thích lỗi:** Minh chứng rõ rằng lỗi nặng vẫn xảy ra trên ảnh chất lượng cao: vị trí khe khớp dịch thấp (`roi_y = 116`) gây lệch pha với lưới ô HOG cố định, và hẹp bất đối xứng một khoang dễ bị lấn át bởi khoang đối diện còn rộng cùng xác suất tiên nghiệm lớn của `KL-0`.
- **Những điều chưa thể kết luận:** Không có bảng chấm thành phần OARSI (điểm hẹp khe khớp vs điểm gai xương) của ca này để biết yếu tố lâm sàng chính quyết định nhãn `KL-3`.

### Ca 5: `9421281L` — `KL-2 → KL-0` (Lệch 2 bậc + Quá tối/tương phản cực thấp | `P(KL-0)=0.976`, `P(KL-2)=0.0002`)
- **Chỉ số ảnh:** `mean = 52.1`, `std = 10.0`, `Laplacian var = 11.4`, `roi_y = 116`. Thẻ chi tiết: [9421281L.png](../error_examples/9421281L.png).
- **Quan sát trực tiếp từ ảnh:** Toàn bộ ảnh rất tối và tương phản cực thấp (`mean = 52.1`, `std = 9.96`), xương chìm trong nền xám tối khiến các gai xương nhỏ bờ rìa và độ sắc bờ sụn rất khó phân biệt; đường khe khớp vẫn thấy mờ và nằm thấp (`roi_y = 116`). Ngược lại, trong hình so sánh `preprocessing_comparison_errors.png`, nhánh B (CLAHE) giúp làm hiện rõ trở lại vân xương và bờ khớp.
- **Giả thuyết giải thích lỗi:** Phơi sáng quá tối trên nhánh A làm biên độ gradient quanh các gai xương nhỏ đặc trưng của `KL-2` bị nén xuống rất thấp; kết hợp dịch chuyển `roi_y = 116` và prior `KL-0`, mô hình tự tin xếp về `KL-0` (`0.976`).
- **Những điều chưa thể kết luận:** Không kết luận áp dụng CLAHE toàn cục sẽ sửa được mọi ca tương tự (trên Validation tổng thể, CLAHE làm giảm Macro-F1 chung của Logistic Regression do tăng nhiễu ở các ảnh vốn đủ sáng).

### Ca 6: `9486408R` — `KL-1 → KL-0` (Cặp nhầm lớn nhất: 161 ca = 19.1% lỗi | `P(KL-0)=0.999`, `P(KL-1)=0.001`)
- **Chỉ số ảnh:** `mean = 156.4`, `std = 38.2`, `Laplacian var = 88.7`, `roi_y = 95`. Thẻ chi tiết: [9486408R.png](../error_examples/9486408R.png).
- **Quan sát trực tiếp từ ảnh:** Ảnh rõ nét, cân đối và sáng đẹp (`lap = 88.7, std = 38.2`). Khe khớp hai bên đều rộng và đối xứng, bờ lồi cầu và mâm chày tương đối trơn láng ở độ phân giải `224×224` (chỉ có một mẩu trắng nhỏ ký hiệu phim ở mép dưới cùng bên trái).
- **Giả thuyết giải thích lỗi:** Đại diện điển hình cho sự chồng lấp giữa `KL-0` và `KL-1` (*Doubtful*: nghi ngờ gai xương nhỏ, hẹp khe khớp chưa rõ). Khi hạ cỡ ảnh về `128×128` và gom gradient theo ô `16×16`, các vi biến đổi rìa khớp bị san phẳng; cộng thêm tỷ lệ `KL-0` gấp `2.18×` `KL-1`, mô hình dự đoán gần tuyệt đối `KL-0` (`0.999`).
- **Những điều chưa thể kết luận:** Không thể xác định sự tồn tại thực sự của gai xương vi thể hay độ đồng thuận giữa các bác sĩ chẩn đoán hình ảnh ở ảnh độ phân giải thấp `224×224`.

### Ca 7: `9663428L` — `KL-3 → KL-2` (Lệch 1 bậc + Nhiễu dị vật phẫu thuật | `P(KL-2)=0.993`, `P(KL-3)=0.005`)
- **Chỉ số ảnh:** `mean = 169.3`, `std = 42.2`, `Laplacian var = 82.9`, `roi_y = 82`. Thẻ chi tiết: [9663428L.png](../error_examples/9663428L.png).
- **Quan sát trực tiếp từ ảnh:** Ảnh rõ nét, thấy hẹp khe khớp mức vừa ở khoang trái và gai xương bờ trong; **điểm đặc biệt nổi bật là sự hiện diện của 2 vít phẫu thuật kim loại sáng trắng có ren** nằm dọc ở giữa đầu dưới xương đùi và đầu trên xương chày. Đáng chú ý trên hình đối chiếu ROI (`preprocessing_comparison_errors.png` và `9663428L.png`), khung ROI (`156×78`) từ `roi.csv` ôm đúng vùng khe khớp ở giữa và **loại bỏ hoàn toàn cả hai vít kim loại ra ngoài vùng cắt**.
- **Giả thuyết giải thích lỗi:** Do mô hình nhánh A trích HOG + GLCM trên toàn ảnh `224×224`, cạnh ren sắc trắng của 2 vít kim loại tạo nhiễu gradient và kết cấu nhân tạo cực mạnh không liên quan đến mức độ thoái hóa khớp, làm sai lệch dự đoán sang `KL-2` (`0.993`).
- **Những điều chưa thể kết luận:** Không có hồ sơ bệnh án để xác nhận loại phẫu thuật cụ thể (dù vị trí vít tương thích với tái tạo dây chằng/kết hợp xương), và chưa sàng lọc thủ công toàn bộ 1,656 ảnh Test để đếm tổng số ảnh có dụng cụ kim loại.

### Ca 8: `9711506L` — `KL-4 → KL-3` (Lệch 1 bậc — bỏ sót 39.2% ca KL-4 | `P(KL-3)=0.999`, `P(KL-4)=0.0003`)
- **Chỉ số ảnh:** `mean = 172.7`, `std = 32.4`, `Laplacian var = 72.3`, `roi_y = 116`. Thẻ chi tiết: [9711506L.png](../error_examples/9711506L.png).
- **Quan sát trực tiếp từ ảnh:** Ảnh rõ nét (`lap = 72.3`), khe khớp hẹp nặng cả hai khoang kèm dải xơ xương dưới sụn sáng rõ ở mâm chày và một khối xương/gai tròn nổi rõ ở bờ phải; đường khe khớp lệch thấp (`roi_y = 116`), vẫn còn quan sát thấy vệt tối khe mảnh chứ chưa mất hoàn toàn khe trên toàn bộ chiều rộng.
- **Giả thuyết giải thích lỗi:** `KL-3` và `KL-4` nằm trên phổ tiến triển liên tục từ hẹp rõ sang hẹp nặng/biến dạng. Trong tập `Train+Val`, số mẫu `KL-3` (`863`) lớn gấp **4.32 lần** `KL-4` (`200`); kết hợp khe khớp dịch thấp `roi_y = 116`, mô hình không trọng số có xu hướng mạnh hạ bậc các ca `KL-4` ranh giới về `KL-3` (`20/51 = 39.2%` ca `KL-4` trên Test).
- **Những điều chưa thể kết luận:** Không thể xác định mức độ biến dạng xương dưới sụn chi tiết mà bác sĩ chấm KL-4 dựa trên phim gốc độ phân giải cao.

---

## 3. Tổng hợp Nguyên nhân & Khuyến nghị Thực nghiệm Tiếp theo

| Nhóm nguyên nhân | Mức độ bằng chứng trong thực nghiệm này | Hướng xử lý tương ứng |
|---|---|---|
| Chồng lấp hình thái giữa các bậc KL liền kề (`67.2%` lỗi có `|err|=1`, đặc biệt `KL-1`) | **Rất mạnh** (định lượng trực tiếp + quan sát `9486408R`, `9711506L`) | Mô hình học sâu (CNN) ở cỡ `224×224` + hàm mất mát thứ bậc (Ordinal/CORAL) |
| Mất cân bằng lớp gây thiên lệch dự đoán thấp (`57.1%` lỗi, `mean err = -0.1002`) | **Rất mạnh** (ma trận nhầm lẫn + Validation `class_weight="balanced"` tăng Macro-F1 `0.4793→0.4891`) | Huấn luyện có trọng số lớp / focal loss / hiệu chuẩn xác suất và ngưỡng QWK trên Validation |
| HOG lưới cố định nhạy dịch chuyển khe khớp (`roi_y=116`) & dị vật ngoài khớp (`9663428L`) | **Mạnh trên các ca đã quan sát** (`9519310L`, `9018389L`, `9663428L`, `9711506L`) | Chạy nhánh **cắt ROI thật** theo `roi.csv` (loại vít kim loại ngoài khớp & căn chỉnh khe khớp về tâm) |
| Phơi sáng cực đoan (quá sáng `9169499L`, quá tối `9421281L`, biên đen gắt `9263153L`) | **Rõ rệt ở một số ca lỗi nặng**, nhưng không chi phối tỷ lệ lỗi toàn cục | Kiểm soát chất lượng ảnh đầu vào + chuẩn hóa tương phản thích ứng (chỉ áp dụng khi `std` quá thấp thay vì CLAHE đại trà) |
