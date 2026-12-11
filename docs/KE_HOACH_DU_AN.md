# KẾ HOẠCH DỰ ÁN: ÁP DỤNG THUẬT TOÁN CÂY QUYẾT ĐỊNH DỰ ĐOÁN NGUY CƠ MẮC BỆNH TIM

> Môn: Kho dữ liệu và Khai phá dữ liệu · **Thời hạn: 8 ngày** · **Nhóm 3 người** · Dữ liệu: **Kaggle Heart Failure Prediction (918 mẫu)** · Công cụ: **Python + Jupyter Notebook** (chọn Python thay cho Weka, theo đề: "chọn 1 trong 2")

## 1. Mục tiêu & phạm vi

- **Bài toán:** phân lớp nhị phân – dự đoán có/không có bệnh tim từ các chỉ số lâm sàng.
- **Kỹ thuật khai phá:** Phân lớp (Classification).
- **Mục tiêu:** tập trung phân tích sâu **1 thuật toán duy nhất là Cây quyết định (Decision Tree – CART)** qua 3 chiến lược (cây mặc định chưa cắt tỉa, tiền cắt tỉa với `GridSearchCV`, hậu cắt tỉa với `ccp_alpha`), chọn cấu hình tối ưu và rút trích luật `IF-ELSE` diễn giải y khoa. Ưu tiên **Recall** (hạn chế bỏ sót người bệnh), kèm F1 và ROC-AUC.
- **Sản phẩm:** 4 notebook, báo cáo tiểu luận đúng cấu trúc đề, slide, bộ câu hỏi vấn đáp.
- **Phạm vi:** không làm Weka. Mục 4 của đề được thay bằng giới thiệu Python và các thư viện (scikit-learn, pandas...), các bước khai phá trên Jupyter, kết quả và phân tích.

## 2. Đối chiếu yêu cầu đề → hạng mục

| Mục trong đề | Nội dung cần có | Nơi thực hiện |
|---|---|---|
| 1. Giới thiệu CSDL | Nguồn Kaggle, số mẫu, số thuộc tính, ý nghĩa thuộc tính | Notebook 01 |
| 2.1 Lấy mẫu | Stratified split, Stratified K-Fold | Notebook 02 |
| 2.2 Làm sạch | Thiếu/sai kiểu, nhiễu, chuẩn hóa, chuyển đổi giá trị | Notebook 02 |
| 3. Kỹ thuật khai phá | Lý thuyết phân lớp; ý tưởng, input, output, các bước thuật toán Cây quyết định (Gini/Entropy, cắt tỉa) | Báo cáo + Notebook 03 |
| 4. Công cụ | Giới thiệu Python/scikit-learn, các bước, kết quả, phân tích | Notebook 03–04 + báo cáo |
| 5. Tài liệu tham khảo | Danh sách trích dẫn | Báo cáo |

## 3. Dữ liệu: Heart Failure Prediction (Kaggle)

- **Nguồn:** Kaggle – *Heart Failure Prediction Dataset* (fedesoriano), tổng hợp từ 5 bộ dữ liệu bệnh tim (Cleveland, Hungarian, Switzerland, Long Beach VA, Stalog) sau khi loại mẫu trùng. File: `data/raw/heart.csv`.
- **Quy mô (đã kiểm tra trên file):** **918 mẫu**, **12 cột** = 11 đặc trưng + 1 nhãn `HeartDisease`. Không có NaN, không có dòng trùng.
- **Nhãn:** `HeartDisease` (1 = có bệnh: 508 mẫu ≈ 55,3%; 0 = bình thường: 410 mẫu ≈ 44,7%) → khá cân bằng, không bắt buộc SMOTE.
- **Thuộc tính:**

| Thuộc tính | Kiểu | Ý nghĩa |
|---|---|---|
| `Age` | số | Tuổi (năm) |
| `Sex` | phân loại | Giới tính: M (725) / F (193) |
| `ChestPainType` | phân loại | Loại đau ngực: TA (điển hình), ATA (không điển hình), NAP (không do tim), ASY (không triệu chứng) |
| `RestingBP` | số | Huyết áp nghỉ (mm Hg) |
| `Cholesterol` | số | Cholesterol huyết thanh (mg/dl) |
| `FastingBS` | nhị phân | Đường huyết đói > 120 mg/dl (1/0) |
| `RestingECG` | phân loại | ECG lúc nghỉ: Normal, ST (bất thường sóng ST-T), LVH (phì đại thất trái) |
| `MaxHR` | số | Nhịp tim tối đa đạt được |
| `ExerciseAngina` | nhị phân | Đau thắt ngực khi gắng sức (Y/N) |
| `Oldpeak` | số | Mức chênh xuống đoạn ST khi gắng sức so với nghỉ |
| `ST_Slope` | phân loại | Độ dốc đoạn ST: Up, Flat, Down |
| `HeartDisease` | nhãn | 1 = có bệnh tim, 0 = không |

- **Vấn đề chất lượng đã phát hiện (trọng tâm phần làm sạch):**
  - `Cholesterol = 0` ở **172 dòng** (~18,7%) → thực chất là giá trị thiếu được mã hóa bằng 0.
  - `RestingBP = 0` ở **1 dòng** → bất hợp lý.
  - `Oldpeak < 0` ở **13 dòng** → cần kiểm tra và quyết định giữ hay xử lý.
  - Biến chữ (`Sex, ChestPainType, RestingECG, ExerciseAngina, ST_Slope`) cần mã hóa.
  - Cần kiểm tra outlier ở `RestingBP, Cholesterol, MaxHR, Oldpeak`.

## 4. Cấu trúc thư mục

```
du_doan_benh_tim/
├── YÊU CẦU TIỂU LUẬN KHAI PHÁ DỮ LIỆU.docx
├── KE_HOACH_DU_AN.md
├── requirements.txt
├── data/raw/ , data/processed/
├── notebooks/
│   ├── 01_gioi_thieu_va_EDA.ipynb
│   ├── 02_tien_xu_ly.ipynb
│   ├── 03_xay_dung_mo_hinh.ipynb
│   └── 04_danh_gia_va_so_sanh.ipynb
├── models/  figures/  report/
```

Thư viện (xem `requirements.txt`): `pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, jupyter, ipykernel`.

## 5. Quy trình chi tiết

### Notebook 01 – Giới thiệu & EDA
1. Tải dữ liệu vào `data/raw/`; nêu số mẫu, số thuộc tính, kiểu dữ liệu.
2. Bảng từ điển dữ liệu (ý nghĩa, kiểu, miền giá trị từng thuộc tính).
3. EDA: phân bố nhãn, thống kê mô tả, histogram/boxplot theo nhãn, ma trận tương quan, countplot biến phân loại.
4. Ghi nhận phát hiện: mất cân bằng, thiếu, outlier.

### Notebook 02 – Tiền xử lý
- **Lấy mẫu:** `train_test_split(test_size=0.2, stratify=y, random_state=42)`; đánh giá bằng **Stratified K-Fold (k=5, có thể lặp)**. Với 918 mẫu, CV cho ước lượng ổn định hơn một lần chia. Nhãn khá cân bằng (55/45) nên không cần SMOTE (chỉ thử như phần tùy chọn).
- **Thiếu/sai kiểu:** dữ liệu không có NaN nên phải phát hiện thiếu ẩn: `Cholesterol = 0` (172 dòng) và `RestingBP = 0` (1 dòng) → chuyển thành NaN, thêm cột cờ `Cholesterol_missing`. Đã so sánh bằng CV trên train: xóa dòng (mất 17,6% dữ liệu và lệch tỉ lệ nhãn 55,3% → 47,9%), median (có/không cờ), KNN Imputer. **Chọn: median + cờ** (không dùng median theo nhãn vì gây rò rỉ nhãn). `Oldpeak < 0` (13 dòng) giữ nguyên.
- **Nhiễu:** đã kiểm tra IQR và Z-score trên `Age, RestingBP, Cholesterol, MaxHR, Oldpeak`; **giữ** các ngoại lai vì là ca lâm sàng hợp lệ (đa số là ca bệnh), xóa sẽ làm tăng False Negative.
- **Chuẩn hóa thang đo:** Vì thuật toán duy nhất là Cây quyết định (chia ngưỡng từng biến độc lập, bất biến với phép biến đổi đơn điệu), **bỏ `StandardScaler`** để giữ nguyên đơn vị lâm sàng thực (`tuổi`, `mm Hg`, `mg/dl`, `bpm`), giúp cây ở NB03 xuất luật trực quan. (Trong báo cáo nêu rõ lý do kỹ thuật không cần chuẩn hóa thang đo cho cây quyết định).
- **Chuyển đổi:** One-Hot cho `ChestPainType, RestingECG, ST_Slope`; mã hóa 0/1 cho `Sex, ExerciseAngina` (nhãn đã là nhị phân).
- Toàn bộ dùng `Pipeline` + `ColumnTransformer` (19 đặc trưng đầu ra), fit trên train để **tránh rò rỉ dữ liệu**. Chia train/test 734/184 (stratified, `random_state=42`). Xuất `heart_clean.csv`, `train_clean.csv`, `test_clean.csv`, `preprocessor_*.joblib`.

### Notebook 03 – Xây dựng mô hình (Cây quyết định)
Tập trung chuyên sâu vào **1 thuật toán duy nhất: Decision Tree (CART)** và so sánh 3 chiến lược cấu hình trên `RepeatedStratifiedKFold (5×3)`:

| # | Biến thể Cây quyết định | Mục đích |
|---|---|---|
| 1 | **Baseline (Unpruned)** | Cây mặc định (`max_depth=None`) để minh họa mức độ overfitting khi không giới hạn |
| 2 | **Pre-pruning (`GridSearchCV`)** | Tinh chỉnh `criterion` (`gini`/`entropy`), `max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight` (`None`/`balanced`) với `refit="f1"` |
| 3 | **Post-pruning (`ccp_alpha`)** | Dùng `cost_complexity_pruning_path` vẽ đường cong Train vs CV theo `ccp_alpha` và chọn ngưỡng cắt tỉa hậu kỳ tối ưu |

Trình bày đầy đủ lý thuyết phân lớp và thuật toán Cây quyết định (ý tưởng, Gini/Entropy, input, output, các bước thực hiện), vẽ cây quyết định tối ưu theo **ngưỡng lâm sàng thực tế**, xuất tập luật `IF-ELSE` bằng `export_text`, lưu các biến thể mô hình bằng `joblib` (`dt_baseline.joblib`, `dt_prepruned.joblib`, `dt_postpruned.joblib`, `dt_best.joblib`).

### Notebook 04 – Đánh giá & phân tích
- Đánh giá và so sánh 3 biến thể Cây quyết định (Baseline vs Pre-pruned vs Post-pruned) trên tập test độc lập (`n = 184`): Accuracy, Precision, **Recall**, F1, ROC-AUC, confusion matrix, ROC/PR curve.
- Bảng đối chiếu CV (`mean ± std`) và kết quả trên test độc lập.
- Kiểm tra overfitting trước và sau cắt tỉa (so sánh khoảng cách Train vs Test).
- Feature importance (`feature_importances_`) & `permutation_importance` trên Test → xác định yếu tố nguy cơ chính (`ST_Slope`, `ChestPainType`, `Oldpeak`, `ExerciseAngina`, `MaxHR`, `Cholesterol_missing`...).
- Phân tích các ca False Negative theo **nhánh luật của cây** (bệnh nhân bị rơi vào nút lá nào), phân tích đánh đổi Precision–Recall theo ngưỡng xác suất (threshold tuning).
- Kết luận, hạn chế (phương sai cao và ranh giới vuông góc trục của cây đơn lẻ; dữ liệu gộp từ nhiều nguồn; test nhỏ 184 mẫu; `Cholesterol_missing` có thể phản ánh nguồn thu thập; chưa kiểm chứng ngoài), hướng phát triển (Random Forest, Gradient Boosting/XGBoost).

**Kết quả thực tế trên test (n = 184):**

| Biến thể Cây quyết định | Độ sâu | Số nút lá | Accuracy | Precision | Recall | F1 | ROC-AUC | FN |
|---|---|---|---|---|---|---|---|---|
| Baseline (Unpruned) | 12 | 107 | 73,91% | 78,12% | 73,53% | 75,76% | 73,96% | 27 |
| Pre-pruned (`GridSearchCV`) | 4 | 15 | 79,35% | **82,00%** | 80,39% | 81,19% | 86,13% | 20 |
| **Post-pruned (`ccp_alpha=0,0103`)** | **3** | **5** | **80,43%** | 78,45% | **89,22%** | **83,49%** | **86,88%** | **11** |

Nhận xét: Cây mặc định overfit nặng (Gap AUC = 26,04%). Trên CV (5×3), Pre-pruned và Post-pruned tương đương nhau (`F1` 85,41% vs 85,61%; `Recall` 87,19% vs 86,87%); chênh lệch 9 ca trên Test nhỏ (184 mẫu) có thể do dao động chọn mẫu. Thống nhất chọn **Post-pruned** (`dt_best.joblib`) vì gọn (5 nút lá) và dễ diễn giải nhất.
- Kết luận, hạn chế (cây đơn ranh giới vuông góc trục và xác suất rời rạc; dữ liệu gộp từ nhiều nguồn, Cholesterol thiếu ~19%, test nhỏ 184 mẫu, chưa kiểm chứng ngoài), hướng phát triển (Random Forest / XGBoost).

## 6. Lịch trình 8 ngày (08/12 → 16/12)

| Ngày | Công việc chung | Đầu ra |
|---|---|---|
| 1 (08/12) | Họp nhóm, chốt kế hoạch, cài môi trường, tải dữ liệu, tạo repo/thư mục | Môi trường chạy được, data raw |
| 2 | EDA (NB01); song song bắt đầu viết lý thuyết phân lớp | NB01, nháp mục 1 |
| 3 | Tiền xử lý (NB02); chuẩn bị khung mô hình | NB02, `heart_clean.csv`, nháp mục 2 |
| 4 | Huấn luyện baseline + CV các thuật toán (NB03) | Bảng baseline |
| 5 | Tinh chỉnh siêu tham số, đánh giá, feature importance (NB03–04) | NB03, NB04, hình/bảng |
| 6 | Viết báo cáo mục 3–4 (thuật toán, thực nghiệm, phân tích) | Báo cáo bản nháp đầy đủ |
| 7 | Ghép báo cáo, rà soát chéo, làm slide, tài liệu tham khảo | Báo cáo + slide hoàn chỉnh |
| 8 (16/12) | Chạy lại notebook từ đầu kiểm tra tái lập, tập vấn đáp, nộp | Nộp bài |

> Dự phòng: ngày 7–8 là đệm. Nếu trễ, bỏ phần tùy chọn (SMOTE, XGBoost, SHAP).

## 7. Phân công nhóm 3 người

| Thành viên | Phần việc chính | Phần báo cáo |
|---|---|---|
| **TV1 – Dữ liệu** | NB01 (EDA), NB02 (tiền xử lý), xuất dữ liệu sạch | Mục 1, mục 2 |
| **TV2 – Mô hình** | NB03: xây dựng, CV, tinh chỉnh Decision Tree (Baseline, Pre-pruning, Post-pruning `ccp_alpha`), rút trích luật | Mục 3 (lý thuyết phân lớp + thuật toán Cây quyết định) |
| **TV3 – Đánh giá & tổng hợp** | NB04: đánh giá, so sánh, giải thích; slide; ghép báo cáo, tài liệu tham khảo | Mục 4, 5, kết luận |

Quy tắc phối hợp: họp ngắn cuối mỗi ngày (10–15 phút); thống nhất `random_state=42` và đường dẫn dữ liệu; mỗi người **đọc hiểu và có thể giải thích phần của hai người còn lại ở mức tổng quan** vì vấn đáp chiếm 50% điểm cá nhân.

## 8. Rủi ro & lưu ý

| Rủi ro | Cách giảm thiểu |
|---|---|
| Dữ liệu nhỏ → kết quả dao động | Repeated Stratified K-Fold, báo cáo mean ± std |
| Rò rỉ dữ liệu | Mọi bước học tham số nằm trong `Pipeline` |
| Overfitting | CV, giới hạn độ sâu cây, so sánh train/test |
| Thiếu thời gian | Ưu tiên phần bắt buộc; phần tùy chọn bỏ nếu trễ |
| Lệch tiến độ giữa các thành viên | Họp cuối ngày, TV1 giao dữ liệu sạch sớm (hết ngày 3) |
| Không nắm bài khi vấn đáp | Mỗi người tự viết phần giải thích của mình, tập hỏi đáp chéo ngày 8 |

## 9. Checklist hoàn thành

- [ ] Số mẫu, số thuộc tính, mô tả thuộc tính
- [ ] Mô tả kỹ thuật lấy mẫu
- [ ] Xử lý thiếu, kiểu dữ liệu, nhiễu, chuẩn hóa, chuyển đổi
- [ ] Giới thiệu kỹ thuật phân lớp + thuật toán Cây quyết định (ý tưởng, input, output, các bước, Gini/Entropy, cắt tỉa)
- [ ] Giới thiệu Python/scikit-learn + các bước + kết quả + phân tích
- [ ] Biểu đồ/bảng kết quả, kết luận
- [ ] Nêu hạn chế: test nhỏ (184), `Cholesterol_missing` có thể là dấu vết nguồn dữ liệu, điểm CV sau tinh chỉnh hơi lạc quan, chưa kiểm chứng ngoài
- [ ] Tài liệu tham khảo (Kaggle; Detrano et al. 1989; Han & Kamber; scikit-learn)
- [ ] Notebook chạy lại từ đầu không lỗi
- [ ] Slide và câu hỏi vấn đáp
- [ ] Ghi chú: mô hình học thuật, **không thay thế chẩn đoán y khoa**
