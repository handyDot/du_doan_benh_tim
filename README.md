# Dự đoán nguy cơ mắc bệnh tim bằng thuật toán Cây quyết định

Tiểu luận môn **Kho dữ liệu và Khai phá dữ liệu**. Dự án áp dụng kỹ thuật **phân lớp (classification)** với thuật toán **Cây quyết định (Decision Tree)** để dự đoán một người có bệnh tim hay không dựa trên các chỉ số lâm sàng và rút trích luật `IF-ELSE` dễ diễn giải. Mã nguồn viết bằng Python và chạy trên Jupyter Notebook.

## Dữ liệu

- **Nguồn:** Kaggle – [Heart Failure Prediction Dataset (fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), file `data/raw/heart.csv`.
- **Quy mô:** 918 mẫu, 11 đặc trưng và 1 nhãn `HeartDisease` (1 = có bệnh: 508 mẫu, 55,3%; 0 = không: 410 mẫu, 44,7%).
- **Đặc trưng:** `Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope`.
- **Vấn đề chất lượng:** `Cholesterol = 0` ở 172 dòng (thiếu ẩn), `RestingBP = 0` ở 1 dòng, `Oldpeak < 0` ở 13 dòng, 5 biến dạng chữ cần mã hóa.

## Phương pháp

| Notebook                 | Nội dung                                                                                                                                                                                                     |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `01_gioi_thieu_va_EDA`   | Từ điển dữ liệu, thống kê mô tả, phân bố nhãn, tương quan, phát hiện vấn đề chất lượng                                                                                                                       |
| `02_tien_xu_ly`          | `0 → NaN`, cờ `Cholesterol_missing`, kiểm tra outlier (IQR, Z-score), chia train/test phân tầng 80/20, so sánh các cách điền thiếu, `Pipeline` + `ColumnTransformer` (median, One-Hot / 0-1; **bỏ `StandardScaler`** để giữ đơn vị y khoa thực cho luật cây) |
| `03_xay_dung_mo_hinh`    | Lý thuyết phân lớp & chuyên sâu **Cây quyết định (CART)**; so sánh 3 chiến lược: cây mặc định (Baseline), tiền cắt tỉa (Pre-pruning qua `GridSearchCV`) và hậu cắt tỉa (Post-pruning qua `ccp_alpha`); trực quan hóa cây và rút trích luật `IF-ELSE` |
| `04_danh_gia_va_so_sanh` | Đánh giá các biến thể Cây quyết định trên test độc lập, ROC/PR, kiểm tra overfitting trước/sau cắt tỉa, feature/permutation importance, phân tích False Negative theo nhánh luật và đánh đổi ngưỡng |

Toàn bộ bước học tham số (như điền giá trị thiếu bằng `SimpleImputer`) nằm trong `Pipeline` và chỉ fit trên train để tránh rò rỉ dữ liệu. Với Cây quyết định, thang đo gốc của biến số được giữ nguyên (không dùng `StandardScaler`) nhằm bảo toàn ngưỡng lâm sàng thực tế khi đọc luật.

## Kết quả chính (tập test độc lập, n = 184)

| Biến thể Cây quyết định | Độ sâu | Số nút lá | Accuracy | Precision | Recall | F1 | ROC-AUC | FN |
|---|---|---|---|---|---|---|---|---|
| Baseline (Unpruned) | 12 | 107 | 73,91% | 78,12% | 73,53% | 75,76% | 73,96% | 27 |
| Pre-pruned (`GridSearchCV`) | 4 | 15 | 79,35% | **82,00%** | 80,39% | 81,19% | 86,13% | 20 |
| **Post-pruned (`ccp_alpha = 0,0103`)** | **3** | **5** | **80,43%** | 78,45% | **89,22%** | **83,49%** | **86,88%** | **11** |

- Cắt tỉa giúp giảm overfitting rõ rệt: chênh lệch ROC-AUC giữa Train và Test giảm từ **26,04%** (Baseline) xuống **7,81%** (Pre-pruned) và **2,92%** (Post-pruned).
- Trên Repeated Stratified CV (5×3), **Pre-pruned** (`Recall 87,19%`, `F1 85,41%`, `AUC 90,03%`) và **Post-pruned** (`Recall 86,87%`, `F1 85,61%`, `AUC 89,04%`) đạt hiệu năng **tương đương nhau**. Chênh lệch 9 ca trên 102 ca bệnh ở tập Test nhiều khả năng phản ánh biến động mẫu của tập Test nhỏ (184 mẫu).
- Nhóm thống nhất chọn **Post-pruned (`ccp_alpha = 0,0103`)** làm mô hình đại diện (`dt_best.joblib`) vì cấu trúc rất gọn (3 tầng, 5 nút lá) với 3 đặc trưng cốt lõi (`ST_Slope_Up`, `ChestPainType_ASY`, `Oldpeak <= 0,45` mm), dễ giải thích cho người dùng lâm sàng.

## Hạn chế

- Cây quyết định đơn lẻ chia ranh giới vuông góc với trục tọa độ, nhạy cảm với biến động mẫu và xác suất dự đoán bị rời rạc theo số nút lá.
- Tập test nhỏ (184 mẫu), kết quả có thể dao động; phần thử nghiệm ngưỡng xác suất trong NB04 chỉ minh họa sự đánh đổi Precision–Recall (không dùng để chọn ngưỡng trên Test).
- Dữ liệu gộp từ nhiều nguồn; `Cholesterol_missing` có thể phản ánh nguồn thu thập chứ không phải yếu tố lâm sàng.
- Chưa kiểm chứng trên dữ liệu bên ngoài.

## Cấu trúc thư mục

```
du_doan_benh_tim/
├── KE_HOACH_DU_AN.md                  # Kế hoạch chi tiết (8 ngày, nhóm 3 người)
├── TONG_HOP_KIEN_THUC_VA_KY_THUAT.md  # Tổng hợp kiến thức & kỹ thuật từng notebook
├── README.md
├── requirements.txt
├── data/raw/heart.csv       # Dữ liệu gốc
├── data/processed/          # heart_clean, train/test, kết quả CV và test
├── notebooks/               # 01 EDA · 02 Tiền xử lý · 03 Mô hình · 04 Đánh giá
├── models/                  # Pipeline đã lưu (.joblib)
├── figures/                 # Biểu đồ xuất ra
├── report/
└── YÊU CẦU TIỂU LUẬN KHAI PHÁ DỮ LIỆU.docx
```

## Cách chạy

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Chạy lần lượt notebook 01 → 04 trong `notebooks/` (NB02 tạo dữ liệu và bộ tiền xử lý cho NB03, NB03 lưu mô hình cho NB04).

## Tiến độ và phân công

- **Thời hạn:** 8 ngày (08/12 → 16/12/2026), nhóm 3 người.
- **TV1:** dữ liệu, EDA, tiền xử lý (NB01–02).
- **TV2:** xây dựng và tinh chỉnh mô hình (NB03).
- **TV3:** đánh giá, slide, tổng hợp báo cáo (NB04).

Chi tiết xem [KE_HOACH_DU_AN.md](KE_HOACH_DU_AN.md).

## Lưu ý

Dự án phục vụ học tập. Mô hình **không thay thế chẩn đoán y khoa**.

## Tài liệu tham khảo

- fedesoriano, _Heart Failure Prediction Dataset_, Kaggle.
- Detrano R. et al., 1989, _International application of a new probability algorithm for the diagnosis of coronary artery disease_.
- Han J., Kamber M., _Data Mining: Concepts and Techniques_.
- Pedregosa F. et al., _Scikit-learn: Machine Learning in Python_, JMLR, 2011.
