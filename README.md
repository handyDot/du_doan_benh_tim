# Dự đoán nguy cơ mắc bệnh tim bằng các thuật toán phân loại

Tiểu luận môn **Kho dữ liệu và Khai phá dữ liệu**. Dự án áp dụng kỹ thuật **phân lớp (classification)** để dự đoán một người có bệnh tim hay không, dựa trên các chỉ số lâm sàng. Mã nguồn viết bằng Python và chạy trên Jupyter Notebook

## Dữ liệu

- **Nguồn:** Kaggle – [Heart Failure Prediction Dataset (fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), file `data/raw/heart.csv`.
- **Quy mô:** 918 mẫu, 11 đặc trưng và 1 nhãn `HeartDisease` (1 = có bệnh: 508 mẫu, 55,3%; 0 = không: 410 mẫu, 44,7%).
- **Đặc trưng:** `Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope`.
- **Vấn đề chất lượng:** `Cholesterol = 0` ở 172 dòng (thiếu ẩn), `RestingBP = 0` ở 1 dòng, `Oldpeak < 0` ở 13 dòng, 5 biến dạng chữ cần mã hóa.

## Phương pháp

| Notebook                 | Nội dung                                                                                                                                                                                                     |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `01_gioi_thieu_va_EDA`   | Từ điển dữ liệu, thống kê mô tả, phân bố nhãn, tương quan, phát hiện vấn đề chất lượng                                                                                                                       |
| `02_tien_xu_ly`          | `0 → NaN`, cờ `Cholesterol_missing`, kiểm tra outlier (IQR, Z-score), chia train/test phân tầng 80/20, so sánh các cách điền thiếu, `Pipeline` + `ColumnTransformer` (median, StandardScaler, One-Hot)       |
| `03_xay_dung_mo_hinh`    | Lý thuyết phân lớp, 4 thuật toán (Logistic Regression, Decision Tree, Random Forest, SVM-RBF), baseline bằng Repeated Stratified CV (5×3), tinh chỉnh `GridSearchCV` (refit theo F1), cây quyết định và luật |
| `04_danh_gia_va_so_sanh` | Đánh giá trên test độc lập, ROC/PR, kiểm tra overfitting, permutation importance, phân tích False Negative                                                                                                   |

Toàn bộ bước học tham số (imputer, scaler) nằm trong `Pipeline` và chỉ fit trên train để tránh rò rỉ dữ liệu.

## Kết quả chính (tập test độc lập, n = 184)

| Mô hình             | Accuracy  | Precision | Recall    | F1        | ROC-AUC   | FN  |
| ------------------- | --------- | --------- | --------- | --------- | --------- | --- |
| Logistic Regression | 0,891     | 0,887     | 0,922     | 0,904     | 0,934     | 8   |
| Decision Tree       | 0,794     | 0,820     | 0,804     | 0,812     | 0,861     | 20  |
| Random Forest       | 0,886     | 0,872     | **0,931** | 0,901     | 0,932     | 7   |
| SVM (RBF)           | **0,897** | **0,903** | 0,912     | **0,907** | **0,941** | 9   |

- Random Forest có Recall cao nhất (bỏ sót 7/102 ca bệnh). SVM dẫn đầu Accuracy, Precision, F1 và ROC-AUC.
- Logistic Regression, Random Forest và SVM tương đương nhau; chênh lệch chỉ khoảng 1–3 ca trên 184 mẫu, nên chưa kết luận chắc mô hình nào tốt nhất. Decision Tree kém hơn rõ rệt và overfit nhiều nhất.
- Yếu tố quan trọng nhất theo permutation importance: `ST_Slope`, sau đó là `ChestPainType`, `Oldpeak`, `Sex`.

## Hạn chế

- Tập test nhỏ (184 mẫu), kết quả có thể dao động.
- Dữ liệu gộp từ nhiều nguồn; `Cholesterol_missing` có thể phản ánh nguồn thu thập chứ không phải yếu tố lâm sàng.
- Siêu tham số được chọn trên cùng các fold CV, nên điểm CV sau tinh chỉnh hơi lạc quan.
- Chưa kiểm chứng trên dữ liệu bên ngoài.

## Cấu trúc thư mục

```
du_doan_benh_tim/
├── KE_HOACH_DU_AN.md        # Kế hoạch chi tiết (8 ngày, nhóm 3 người)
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
