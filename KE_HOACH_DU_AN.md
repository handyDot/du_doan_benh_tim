# KẾ HOẠCH DỰ ÁN: ÁP DỤNG CÁC THUẬT TOÁN PHÂN LOẠI DỰ ĐOÁN NGUY CƠ MẮC BỆNH TIM

> Môn: Kho dữ liệu và Khai phá dữ liệu · **Thời hạn: 8 ngày** · **Nhóm 3 người** · Dữ liệu: **Kaggle Heart Failure Prediction (918 mẫu)** · Công cụ: **Python + Jupyter Notebook** (chọn Python thay cho Weka, theo đề: "chọn 1 trong 2")

## 1. Mục tiêu & phạm vi

- **Bài toán:** phân lớp nhị phân – dự đoán có/không có bệnh tim từ các chỉ số lâm sàng.
- **Kỹ thuật khai phá:** Phân lớp (Classification).
- **Mục tiêu:** so sánh 4 thuật toán (LR, Decision Tree, Random Forest, SVM), chọn mô hình tốt nhất. Ưu tiên **Recall** (hạn chế bỏ sót người bệnh), kèm F1 và ROC-AUC.
- **Sản phẩm:** 4 notebook, báo cáo tiểu luận đúng cấu trúc đề, slide, bộ câu hỏi vấn đáp.
- **Phạm vi:** không làm Weka. Mục 4 của đề được thay bằng giới thiệu Python và các thư viện (scikit-learn, pandas...), các bước khai phá trên Jupyter, kết quả và phân tích.

## 2. Đối chiếu yêu cầu đề → hạng mục

| Mục trong đề | Nội dung cần có | Nơi thực hiện |
|---|---|---|
| 1. Giới thiệu CSDL | Nguồn Kaggle, số mẫu, số thuộc tính, ý nghĩa thuộc tính | Notebook 01 |
| 2.1 Lấy mẫu | Stratified split, Stratified K-Fold | Notebook 02 |
| 2.2 Làm sạch | Thiếu/sai kiểu, nhiễu, chuẩn hóa, chuyển đổi giá trị | Notebook 02 |
| 3. Kỹ thuật khai phá | Lý thuyết phân lớp; ý tưởng, input, output, các bước từng thuật toán | Báo cáo + Notebook 03 |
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
- **Chuẩn hóa:** StandardScaler cho 5 biến số (cần cho LR, SVM).
- **Chuyển đổi:** One-Hot cho `ChestPainType, RestingECG, ST_Slope`; mã hóa 0/1 cho `Sex, ExerciseAngina` (nhãn đã là nhị phân).
- Toàn bộ dùng `Pipeline` + `ColumnTransformer` (19 đặc trưng đầu ra), fit trên train để **tránh rò rỉ dữ liệu**. Chia train/test 734/184 (stratified, `random_state=42`). Xuất `heart_clean.csv`, `train_clean.csv`, `test_clean.csv`, `preprocessor_*.joblib`.

### Notebook 03 – Xây dựng mô hình
Đã thực hiện **4 thuật toán** đại diện cho 4 họ phương pháp (KNN và Naive Bayes không đưa vào):

| # | Thuật toán | Lý do |
|---|---|---|
| 1 | Logistic Regression | Baseline tuyến tính, dễ diễn giải |
| 2 | Decision Tree | Dễ giải thích, rút được luật IF-ELSE |
| 3 | Random Forest | Ensemble bagging |
| 4 | SVM (RBF) | Biên phi tuyến, tốt trên dữ liệu vừa/nhỏ |

Mỗi thuật toán đã có phần ý tưởng, input, output, các bước trong notebook. Quy trình: baseline (Stratified 5-Fold và Repeated 5×3) → `GridSearchCV` cho cả 4 mô hình (`refit="f1"`, ghi nhận thêm recall, precision, ROC-AUC) → lưu pipeline bằng `joblib` (`lr/dt/rf/svm_best.joblib`).

### Notebook 04 – Đánh giá & phân tích
- Accuracy, Precision, **Recall**, F1, ROC-AUC, confusion matrix, ROC curve.
- Bảng so sánh (mean ± std qua CV) và kết quả trên test độc lập.
- Kiểm tra overfitting (train vs test).
- Feature importance / permutation importance → yếu tố nguy cơ chính: `ST_Slope` (nổi bật nhất), `ChestPainType`, `Oldpeak`, `Sex`, `Cholesterol_missing`.
- Phân tích ca False Negative, đánh đổi precision/recall.

**Kết quả thực tế trên test (n = 184):**

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | FN |
|---|---|---|---|---|---|---|
| Logistic Regression | 0,891 | 0,887 | 0,922 | 0,904 | 0,934 | 8 |
| Decision Tree | 0,794 | 0,820 | 0,804 | 0,812 | 0,861 | 20 |
| Random Forest | 0,886 | 0,872 | **0,931** | 0,901 | 0,932 | 7 |
| SVM (RBF) | **0,897** | **0,903** | 0,912 | **0,907** | **0,941** | 9 |

Nhận xét: LR, RF, SVM tương đương nhau (chênh 1–3 ca trên 184 mẫu, chưa đủ để khẳng định mô hình tốt nhất); RF có Recall cao nhất, SVM tốt nhất về F1 và ROC-AUC; Decision Tree kém rõ rệt và overfit nhiều nhất.
- Kết luận, hạn chế (dữ liệu gộp từ nhiều nguồn, Cholesterol thiếu ~19%, chưa kiểm chứng ngoài), hướng phát triển.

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
| **TV2 – Mô hình** | NB03: xây dựng, CV, tinh chỉnh LR, DT, RF, SVM | Mục 3 (lý thuyết + thuật toán) |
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
- [ ] Giới thiệu kỹ thuật phân lớp + ≥ 4 thuật toán (ý tưởng, input, output, các bước)
- [ ] Giới thiệu Python/scikit-learn + các bước + kết quả + phân tích
- [ ] Biểu đồ/bảng kết quả, kết luận
- [ ] Nêu hạn chế: test nhỏ (184), `Cholesterol_missing` có thể là dấu vết nguồn dữ liệu, điểm CV sau tinh chỉnh hơi lạc quan, chưa kiểm chứng ngoài
- [ ] Tài liệu tham khảo (Kaggle; Detrano et al. 1989; Han & Kamber; scikit-learn)
- [ ] Notebook chạy lại từ đầu không lỗi
- [ ] Slide và câu hỏi vấn đáp
- [ ] Ghi chú: mô hình học thuật, **không thay thế chẩn đoán y khoa**
