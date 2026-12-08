# Dự đoán nguy cơ mắc bệnh tim bằng các thuật toán phân loại

Tiểu luận môn **Kho dữ liệu và Khai phá dữ liệu**. Dự án áp dụng kỹ thuật **phân lớp (classification)** để dự đoán một người có nguy cơ mắc bệnh tim hay không, dựa trên các chỉ số lâm sàng. Mã nguồn viết bằng Python và chạy trên Jupyter Notebook.

## Dữ liệu

- **Nguồn:** Kaggle – *https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction* (fedesoriano), file `data/raw/heart.csv`.
- **Quy mô:** 918 mẫu, 11 đặc trưng và 1 nhãn `HeartDisease` (1 = có bệnh: 508 mẫu, 0 = không: 410 mẫu).
- **Đặc trưng:** `Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope`.
- **Vấn đề chất lượng:** `Cholesterol = 0` ở 172 dòng (thiếu ẩn), `RestingBP = 0` ở 1 dòng, `Oldpeak < 0` ở 13 dòng, 5 biến dạng chữ cần mã hóa.

## Phương pháp

1. **EDA:** phân bố nhãn, thống kê mô tả, tương quan.
2. **Tiền xử lý:** lấy mẫu phân tầng (stratified split 80/20 và Stratified K-Fold); xử lý giá trị thiếu và nhiễu; chuẩn hóa; One-Hot. Dùng `Pipeline` để tránh rò rỉ dữ liệu.
3. **Mô hình:** Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, SVM; tinh chỉnh bằng `GridSearchCV`.
4. **Đánh giá:** Accuracy, Precision, **Recall**, F1, ROC-AUC, confusion matrix; phân tích tầm quan trọng đặc trưng và các ca bỏ sót (False Negative).

Công cụ khai phá: **Python (scikit-learn)**. Dự án không dùng Weka, vì đề cho chọn một trong hai công cụ.

## Cấu trúc thư mục

```
du_doan_benh_tim/
├── KE_HOACH_DU_AN.md        # Kế hoạch chi tiết (8 ngày, nhóm 3 người)
├── README.md
├── requirements.txt         # (sẽ tạo)
├── data/raw/heart.csv       # Dữ liệu gốc
├── data/processed/          # Dữ liệu sau làm sạch
├── notebooks/               # 01 EDA · 02 Tiền xử lý · 03 Mô hình · 04 Đánh giá
├── models/  figures/  report/
└── YÊU CẦU TIỂU LUẬN KHAI PHÁ DỮ LIỆU.docx
```

## Cách chạy

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
jupyter notebook
```

Chạy lần lượt các notebook từ 01 đến 04 trong thư mục `notebooks/`.

## Tiến độ và phân công

- **Thời hạn:** 8 ngày (08/12 → 16/12/2026).
- **TV1:** dữ liệu, EDA, tiền xử lý.
- **TV2:** xây dựng và tinh chỉnh mô hình.
- **TV3:** đánh giá, slide, tổng hợp báo cáo.

Chi tiết xem [KE_HOACH_DU_AN.md](KE_HOACH_DU_AN.md).

## Lưu ý

Dự án phục vụ học tập. Mô hình **không thay thế chẩn đoán y khoa**.

## Tài liệu tham khảo

- fedesoriano, _Heart Failure Prediction Dataset_, Kaggle.
- Detrano R. et al., 1989, _International application of a new probability algorithm for the diagnosis of coronary artery disease_.
- Han J., Kamber M., _Data Mining: Concepts and Techniques_.
- Pedregosa F. et al., _Scikit-learn: Machine Learning in Python_, JMLR, 2011.
