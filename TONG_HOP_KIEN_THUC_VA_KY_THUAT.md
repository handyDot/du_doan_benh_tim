# TỔNG HỢP KIẾN THỨC VÀ KỸ THUẬT TRIỂN KHAI THEO TỪNG NOTEBOOK

> Tài liệu sống (living documentation) tổng hợp toàn bộ **kiến thức nền tảng** (toán học, thống kê, khai phá dữ liệu, y khoa) và **kỹ thuật lập trình Python/scikit-learn** áp dụng trong từng notebook của dự án **Dự đoán nguy cơ mắc bệnh tim**.  
> **Nguyên tắc duy trì:** Mỗi khi khởi tạo mới hoặc chỉnh sửa bất kỳ notebook nào (`01` → `04`), tài liệu này sẽ được cập nhật đồng bộ theo trạng thái mới nhất của notebook đó.

---

## Nhật ký cập nhật theo Notebook

| Notebook | Trạng thái | Lần cập nhật gần nhất | Ghi chú |
|---|---|---|---|
| [01_gioi_thieu_va_EDA.ipynb](notebooks/01_gioi_thieu_va_EDA.ipynb) | Đã khởi tạo | 08/12/2026 | Hoàn thành 29 cells (tổng quan, từ điển dữ liệu, thống kê mô tả, EDA, kiểm tra thiếu ẩn & IQR outlier) |
| [02_tien_xu_ly.ipynb](notebooks/02_tien_xu_ly.ipynb) | Đã khởi tạo & chạy kiểm chứng | 10/12/2026 | Hoàn thành 21 cells (làm sạch 2 tầng, chia phân tầng 80/20, so sánh imputation, `ColumnTransformer` + `Pipeline`, xuất dữ liệu sạch & `joblib`) |
| [03_xay_dung_mo_hinh.ipynb](notebooks/03_xay_dung_mo_hinh.ipynb) | Đã khởi tạo & chạy kiểm chứng | 10/12/2026 | Hoàn thành 14 cells với **4 thuật toán** (LR, DT, RF, SVM RBF): lý thuyết, Baseline & Tuned (`RepeatedStratifiedKFold 5x3`, `GridSearchCV`), cây luật, xuất 4 model `.joblib` |
| [04_danh_gia_va_so_sanh.ipynb](notebooks/04_danh_gia_va_so_sanh.ipynb) | Đã khởi tạo & chạy kiểm chứng | 10/12/2026 | Hoàn thành 21 cells: đánh giá trên Test (184 mẫu), ROC & PR curve, Confusion Matrix, kiểm tra overfitting, Permutation Importance, phân tích False Negative & Threshold tuning |

---

## Quy ước kỹ thuật xuyên suốt dự án

- **Môi trường & Kernel:** Python `3.14.7` (Anaconda env `kpdl`), kernel Jupyter `Python (kpdl)`.
- **Độ tái lập (Reproducibility):** Thống nhất `random_state=42` cho mọi bước chia tập dữ liệu, cross-validation và huấn luyện mô hình ngẫu nhiên.
- **Định vị đường dẫn an toàn (`Path`):**
  ```python
  PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
  ```
  Giúp notebook chạy đúng đường dẫn dữ liệu/ảnh/mô hình bất kể thư mục làm việc hiện tại là gốc dự án hay `notebooks/`.
- **Tương thích Pandas 3.x:** Trong Pandas 3.0+, cột chuỗi có kiểu `str` thay vì `object` thuần; khi cần kiểm tra kiểu số/chữ nên dùng `pd.api.types.is_numeric_dtype(col)` hoặc khai báo tường minh danh sách `NUM_COLS`, `CAT_COLS` để tránh cảnh báo `Pandas4Warning`.

---

## Phần 1: Notebook 01 – Giới thiệu cơ sở dữ liệu & Khám phá dữ liệu (EDA)

- **File:** [notebooks/01_gioi_thieu_va_EDA.ipynb](notebooks/01_gioi_thieu_va_EDA.ipynb)
- **Phụ trách chính:** Thành viên 1 (Dữ liệu & EDA)
- **Đối chiếu yêu cầu tiểu luận:** Đáp ứng đầy đủ **Mục 1 – Giới thiệu bộ CSDL** (nguồn UCI/Kaggle, số lượng mẫu, số thuộc tính, ý nghĩa từng thuộc tính) và cung cấp cơ sở thực nghiệm cho **Mục 2 – Tiền xử lý dữ liệu**.

### 1.1. Kiến thức miền dữ liệu & Ý nghĩa các thuộc tính lâm sàng

Bộ dữ liệu `data/raw/heart.csv` (*Heart Failure Prediction Dataset* – tác giả `fedesoriano` trên Kaggle) được hợp nhất từ 5 bộ dữ liệu bệnh tim kinh điển (Cleveland, Hungarian, Switzerland, Long Beach VA, Stalog) sau khi loại bỏ các bản ghi trùng lặp: **918 mẫu**, **12 cột** (**11 đặc trưng đầu vào** + **1 nhãn mục tiêu** `HeartDisease`).

| Nhóm | Thuộc tính | Ý nghĩa lâm sàng & Vai trò trong chẩn đoán tim mạch |
|---|---|---|
| **Nhân khẩu học** | `Age` | Tuổi bệnh nhân (28–77). Tuổi càng cao, nguy cơ xơ vữa động mạch và bệnh tim mạch càng tăng. |
| | `Sex` | Giới tính (`M` / `F`). Trong tập dữ liệu nam giới chiếm ~79% (725/918) và có tỷ lệ mắc bệnh cao hơn. |
| **Triệu chứng đau ngực** | `ChestPainType` | Phân loại đau ngực gồm 4 mức: `TA` (Typical Angina – đau thắt ngực điển hình do thiếu máu cơ tim), `ATA` (Atypical Angina – không điển hình), `NAP` (Non-Anginal Pain – đau không do tim), `ASY` (Asymptomatic – không triệu chứng đau rõ rệt, nhưng trong lâm sàng dễ bỏ sót hoặc bệnh diễn tiến âm thầm). |
| **Chỉ số sinh tồn & xét nghiệm máu** | `RestingBP` | Huyết áp tâm thu lúc nghỉ (mm Hg). Tăng huyết áp là yếu tố nguy cơ tim mạch kinh điển. Giá trị `0` không có ý nghĩa sinh học (lỗi nhập/thiếu). |
| | `Cholesterol` | Cholesterol huyết thanh (mg/dl). Giá trị `0` ở người sống là **thiếu dữ liệu ẩn**, cần phát hiện trước khi phân tích. |
| | `FastingBS` | Đường huyết lúc đói (`1` nếu > 120 mg/dl, `0` nếu ≤ 120 mg/dl) – chỉ dấu liên quan tiểu đường, yếu tố thúc đẩy bệnh mạch vành. |
| **Điện tâm đồ & Gắng sức** | `RestingECG` | Điện tâm đồ lúc nghỉ: `Normal` (bình thường), `ST` (bất thường sóng ST-T), `LVH` (phì đại thất trái theo tiêu chuẩn Estes). |
| | `MaxHR` | Nhịp tim tối đa đạt được khi gắng sức (60–202 bpm). Người có bệnh tim thường bị giới hạn khả năng gắng sức nên `MaxHR` thấp hơn. |
| | `ExerciseAngina` | Xuất hiện đau thắt ngực khi gắng sức (`Y` / `N`) – dấu hiệu thiếu máu cơ tim rất đặc hiệu. |
| | `Oldpeak` | Độ chênh xuống của đoạn ST khi gắng sức so với lúc nghỉ (mm). Độ chênh càng lớn thường phản ánh thiếu máu cơ tim càng nặng. |
| | `ST_Slope` | Hình thái độ dốc đoạn ST ở đỉnh gắng sức: `Up` (dốc lên – thường lành tính), `Flat` (phẳng) và `Down` (dốc xuống – dấu hiệu thiếu máu cơ tim mạnh). |
| **Biến mục tiêu** | `HeartDisease` | `1`: Có bệnh tim (508 mẫu), `0`: Bình thường (410 mẫu). |

### 1.2. Kiến thức thống kê & Khai phá dữ liệu áp dụng trong NB01

1. **Thống kê mô tả (Descriptive Statistics):**
   - **Độ tập trung:** Dùng cả `mean` (trung bình) và `median` (trung vị). Khi dữ liệu bị lệch hoặc có giá trị `0` bất thường (như `Cholesterol`), `median` bền vững hơn `mean` trước các giá trị cực đoan.
   - **Độ phân tán:** Độ lệch chuẩn (`std`), khoảng tứ phân vị $IQR = Q_3 - Q_1$ (phản ánh 50% dữ liệu ở giữa).
   - **Độ lệch phân bố (`skewness`):** Đo mức độ bất đối xứng của phân bố so với phân phối chuẩn (dương = lệch phải, âm = lệch trái).
2. **Kiểm tra cân bằng lớp (Class Balance):**
   - Tỷ lệ `HeartDisease` là **55.34% (1)** và **44.66% (0)** (chênh lệch ~1.24:1). Đây là mức cân bằng tốt, chưa cần ép buộc dùng kỹ thuật tái lấy mẫu như SMOTE ở bước cơ sở; chỉ cần đảm bảo lấy mẫu phân tầng (`Stratified`).
3. **Phát hiện ngoại lai bằng quy tắc IQR (Tukey's Fences):**
   - Công thức ngưỡng:
     $$\text{Lower Bound} = Q_1 - 1.5 \times IQR, \qquad \text{Upper Bound} = Q_3 + 1.5 \times IQR$$
   - **Lưu ý phương pháp luận:** Với cột có nhiều giá trị `0` giả mạo (`Cholesterol`), nếu tính IQR trên toàn bộ cột sẽ làm $Q_1$ bị kéo xuống thấp và tính sai ngưỡng outlier thực tế. Vì vậy NB01 tính IQR **hai lần**: trên dữ liệu gốc và trên phần dữ liệu hợp lệ (`> 0`).
4. **Hệ số tương quan tuyến tính Pearson ($r$):**
   - Đo mức độ liên hệ tuyến tính giữa hai biến số trong đoạn $[-1, +1]$:
     $$r_{X,Y} = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$$
   - **Cảnh báo bẫy diễn giải:** Pearson chỉ đo tương quan **tuyến tính** và rất nhạy với giá trị lỗi. Trong NB01, so sánh trực tiếp ma trận tương quan trên toàn bộ 918 mẫu và tập con `Cholesterol > 0` (746 mẫu) chứng minh cách giá trị thiếu mã hóa bằng `0` làm đảo ngược dấu tương quan.
5. **Phân tích bảng chéo (`crosstab`) & Xác suất có điều kiện:**
   - Tính $P(\text{HeartDisease} = 1 \mid X = x)$ cho từng giá trị của biến phân loại nhằm định lượng sức phân biệt của từng đặc trưng trước khi đưa vào mô hình.

### 1.3. Kỹ thuật lập trình & Thư viện chi tiết trong NB01

| Hạng mục trong NB01 | Hàm / Kỹ thuật sử dụng | Giải thích & Lưu ý triển khai |
|---|---|---|
| **Kiểm tra tổng quan** | `pd.read_csv`, `df.shape`, `df.info()`, `df.isnull().sum()`, `df.duplicated().sum()` | Phân biệt `NaN` tường minh (không có) với lỗi logic/thiếu ẩn (`0`, số âm). |
| **Từ điển dữ liệu động** | `pd.api.types.is_numeric_dtype()`, `df[col].nunique()`, `df[col].unique()` | Tự động tổng hợp miền giá trị min–max hoặc danh sách nhãn mà không phụ thuộc `dtype == 'object'`. |
| **Thống kê mô tả** | `df[NUM_COLS].describe().T`, `.median()`, `.skew()` | Chuyển vị (`.T`) giúp bảng dễ đọc hơn khi nhiều chỉ số; ghép thêm `median` và `skew`. |
| **Tần suất & Tỷ lệ theo nhóm** | `pd.crosstab(df[col], df[TARGET_COL])`, `normalize="index"` | Tính đồng thời số lượng và tỷ lệ `%` mắc bệnh theo từng phân nhóm của biến phân loại. |
| **Biểu đồ phân bố nhãn** | `plt.subplots(1, 2)`, `ax.bar()`, `ax.pie()` | Vẽ song song biểu đồ cột (đếm tuyệt đối) và biểu đồ tròn (tỷ lệ %), ghi nhãn giá trị trực tiếp lên cột. |
| **Histogram theo nhãn** | `sns.histplot(..., hue=TARGET_COL, kde=True, common_norm=False)` | Tham số `common_norm=False` rất quan trọng để đường KDE chuẩn hóa độc lập theo từng nhóm, không bị méo khi kích thước hai lớp hơi lệch nhau. |
| **Boxplot theo nhãn** | `sns.boxplot(..., x=TARGET_COL, y=col, hue=TARGET_COL, legend=False)` | Gán `hue` kèm `legend=False` tuân thủ chuẩn Seaborn ≥ 0.13 khi tô màu theo `palette` để tránh cảnh báo deprecation. |
| **Countplot có nhãn số** | `sns.countplot(...)` + `ax.bar_label(container)` | Tự động hiển thị số lượng mẫu trên đầu mỗi cột trong từng subplot. |
| **Heatmap tương quan** | `sns.heatmap(..., annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True)` | Cố định `vmin=-1, vmax=1, center=0` để màu sắc tương đồng giữa 2 biểu đồ cạnh nhau (918 mẫu vs 746 mẫu). |
| **Kiểm tra thiếu ẩn & IQR** | `np.where(...)`, `df.loc[df[col] > 0, col]`, `quantile(0.25/0.75)` | Xuất `figures/01_*.png` với `dpi=150, bbox_inches="tight"` để giữ chất lượng cao khi chèn vào báo cáo/slide. |

### 1.4. Các phát hiện định lượng thực tế từ `heart.csv`

1. **Tổng quan & Cân bằng lớp:**
   - **918 mẫu**, **12 cột**, **0 NaN**, **0 dòng trùng lặp**.
   - `HeartDisease = 1`: **508 mẫu (55.34%)** | `HeartDisease = 0`: **410 mẫu (44.66%)**.
2. **Chất lượng dữ liệu (trọng tâm xử lý ở NB02):**
   - `Cholesterol == 0`: **172 dòng (18.74%)**, trong đó **152/172 (88.37%)** là ca bệnh tim (`1`) và chỉ 20 ca bình thường (`0`).
   - **Hiệu ứng tương quan giả:** Khi giữ nguyên `Cholesterol = 0`, tương quan Pearson với `HeartDisease` là **`-0.233`** (dễ gây hiểu nhầm rằng cholesterol thấp làm tăng bệnh tim); khi lọc `Cholesterol > 0` (`n = 746`), tương quan đổi chiều thành **`+0.104`**. Đây là bằng chứng mạnh ủng hộ việc vừa chuyển `0` → `NaN` để điền khuyết, vừa thử thêm cột cờ nhị phân `Cholesterol_missing` ở NB02.
   - `RestingBP == 0`: **1 dòng** (bất hợp lý y khoa → cần chuyển `NaN` và điền khuyết).
   - `Oldpeak < 0`: **13 dòng** (9 có bệnh, 4 không bệnh; `min = -2.60`) → cần xem xét giữ nguyên hoặc xử lý nhất quán ở NB02.
   - **Outlier theo IQR (dữ liệu gốc):** `Age`: 0, `RestingBP`: 28, `Cholesterol`: 183 (phần lớn do 172 dòng `= 0`), `MaxHR`: 2, `Oldpeak`: 16.
3. **Đặc trưng có sức phân biệt cao quan sát từ EDA:**
   - `ST_Slope`: `Flat` (**82.83%** bệnh) và `Down` (**77.78%** bệnh) cao hơn rất nhiều so với `Up` (**19.75%** bệnh).
   - `ExerciseAngina`: `Y` (**85.18%** bệnh) vs `N` (**35.10%** bệnh).
   - `ChestPainType`: `ASY` (**79.03%** bệnh, chiếm 496/918 mẫu) vs `TA` (43.48%), `NAP` (35.47%), `ATA` (13.87%).
   - `FastingBS`: `1` (**79.44%** bệnh) vs `0` (**48.01%** bệnh).
   - `Sex`: `M` (**63.17%** bệnh) vs `F` (**25.91%** bệnh).
   - `RestingECG`: `ST` (**65.73%** bệnh), `LVH` (**56.38%** bệnh), `Normal` (**51.63%** bệnh).
   - Biến số phân tách rõ: `Oldpeak` ($r = +0.404$), `MaxHR` ($r = -0.400$), `Age` ($r = +0.282$).

### 1.5. Danh sách biểu đồ xuất ra từ NB01 (`figures/`)

- `figures/01_target_distribution.png`: Phân bố số lượng & tỷ lệ nhãn `HeartDisease`.
- `figures/01_numeric_histograms.png`: Histogram + KDE 5 biến số theo nhãn.
- `figures/01_numeric_boxplots.png`: Boxplot so sánh phân vị & outlier 5 biến số theo nhãn.
- `figures/01_categorical_counts.png`: Countplot 6 biến phân loại/nhị phân theo nhãn.
- `figures/01_correlation_heatmap.png`: So sánh ma trận tương quan (918 mẫu gốc vs 746 mẫu `Cholesterol > 0`).
- `figures/01_hidden_missing_check.png`: Phân bố `HeartDisease` ở nhóm `Cholesterol = 0` vs `Cholesterol > 0`.

### 1.6. Gợi ý câu hỏi vấn đáp nhanh cho Notebook 01

- *Tại sao bộ dữ liệu không có `NaN` nhưng vẫn phải xử lý dữ liệu thiếu?* → Vì giá trị thiếu được mã hóa thành `0` ở `Cholesterol` (172 dòng) và `RestingBP` (1 dòng), không hợp lệ về mặt sinh lý học.
- *Tại sao `Cholesterol` có tương quan âm `-0.23` với bệnh tim trên dữ liệu thô?* → Do 152/172 ca `Cholesterol = 0` nằm ở lớp `HeartDisease = 1`, kéo tương quan xuống âm giả tạo; khi bỏ `0` thì tương quan là `+0.104`.
- *Vì sao chọn `common_norm=False` khi vẽ KDE phân bố theo nhãn?* → Để mật độ của hai lớp `0` và `1` được chuẩn hóa riêng theo quy mô từng lớp, giúp so sánh hình dáng phân bố chính xác.
- *Bộ dữ liệu này có bị mất cân bằng nhãn nghiêm trọng không?* → Không, tỷ lệ 55.34% / 44.66% là khá cân bằng; vẫn dùng stratified split/CV để giữ ổn định tỷ lệ lớp.

---

## Phần 2: Notebook 02 – Tiền xử lý dữ liệu

- **File:** [notebooks/02_tien_xu_ly.ipynb](notebooks/02_tien_xu_ly.ipynb)
- **Phụ trách chính:** Thành viên 1 (Dữ liệu & Tiền xử lý)
- **Đối chiếu yêu cầu tiểu luận:** Đáp ứng đầy đủ **Mục 2.1 (Kỹ thuật lấy mẫu dữ liệu)** và **Mục 2.2 (Làm sạch dữ liệu: thiếu/sai kiểu, nhiễu, chuẩn hóa, chuyển đổi giá trị)**.

### 2.1. Kiến thức phương pháp luận: Quy trình làm sạch 2 tầng & Chống Data Leakage

**Rò rỉ dữ liệu (Data Leakage)** xảy ra khi thông tin từ tập kiểm thử (`Test`) vô tình lọt vào quá trình huấn luyện hoặc biến đổi dữ liệu trên tập huấn luyện (`Train`), làm kết quả đánh giá bị lạc quan giả tạo. Để loại bỏ hoàn toàn rủi ro này, NB02 chia việc làm sạch thành 2 tầng rạch ròi:

1. **Tầng 1 – Làm sạch theo quy tắc cố định (trước khi chia `train/test`):**
   - Chỉ thao tác dựa trên giá trị độc lập của từng dòng, **không** tính toán thống kê tổng hợp (`mean`, `median`, `std`, phân vị) từ toàn bộ 918 dòng:
     - Chuẩn hóa khoảng trắng chuỗi (`str.strip()`), kiểm tra trùng lặp (0 dòng).
     - Tạo cột cờ nhị phân `Cholesterol_missing` (`1` nếu `Cholesterol == 0`, `0` nếu ngược lại).
     - Chuyển `Cholesterol == 0` (172 dòng) và `RestingBP == 0` (1 dòng) thành `NaN`.
     - Kiểm tra ngoại lai (IQR & Z-score) sau khi đã bỏ giá trị `0` giả mạo, kết hợp lập luận y khoa để quyết định giữ/loại.
2. **Tầng 2 – Làm sạch & Biến đổi học tham số (sau khi chia `train/test`, nằm trong `Pipeline`):**
   - Mọi bộ biến đổi học tham số (`SimpleImputer`, `KNNImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`) chỉ được **`fit` trên `X_train`** (hoặc trên từng fold train của Cross-Validation), rồi mới **`transform`** trên `X_test`.
   - **Cảnh báo bẫy phổ biến:** Không dùng *"điền trung vị theo nhóm nhãn `HeartDisease`"* cho mô hình dự đoán, vì ở tập Test và trong thực tế bệnh nhân mới chưa có nhãn `HeartDisease`.

### 2.2. Kiến thức kỹ thuật lấy mẫu, điền khuyết, chuẩn hóa & mã hóa

1. **Kỹ thuật lấy mẫu (Sampling):**
   - **Stratified Train/Test Split (80/20, `random_state=42`):** Chia 918 mẫu thành **734 mẫu Train** và **184 mẫu Test** sao cho tỷ lệ `HeartDisease = 1` được bảo toàn đồng đều (Toàn bộ: **55.34%**, Train: **55.31%**, Test: **55.43%**).
   - **Stratified K-Fold ($k = 5$):** Chia tập Train thành 5 fold giữ nguyên tỷ lệ lớp, giúp ước lượng hiệu năng ổn định (mean ± std) trên bộ dữ liệu cỡ vừa/nhỏ.
2. **Xử lý thiếu dữ liệu & Selection Bias:**
   - Nếu chọn **xóa dòng thiếu (`dropna`)**: Tập Train tụt từ 734 xuống 605 mẫu (mất **17.57%** dữ liệu), đồng thời tỷ lệ bệnh `HeartDisease = 1` giảm mạnh từ **55.31% xuống 47.93%** — gây **lệch chọn mẫu (selection bias)** nghiêm trọng vì phần lớn ca `Cholesterol = 0` là người mắc bệnh tim.
   - So sánh `SimpleImputer(strategy="median")` vs `KNNImputer(n_neighbors=5)` (đặt sau `StandardScaler` để các chiều đo cùng thang đo trước khi tính khoảng cách Euclidean): kết quả CV tương đồng cao; chọn `SimpleImputer(strategy="median")` + cờ `Cholesterol_missing` vì gọn, ổn định và không bị kéo lệch bởi phân phối lệch phải của Cholesterol.
3. **Phát hiện & Xử lý ngoại lai (Outliers):**
   - Sau khi chuyển `0 -> NaN`, số điểm vượt ngưỡng trên toàn tập:
     - `Age`: 0 (IQR & $|Z|>3$).
     - `RestingBP` (`[80, 200]`): 27 (IQR), 7 ($|Z|>3$).
     - `Cholesterol` (`[85, 603]`): 23 (IQR), 8 ($|Z|>3$).
     - `MaxHR` (`[60, 202]`): 2 (IQR), 1 ($|Z|>3$).
     - `Oldpeak` (`[-2.6, 6.2]`): 16 (IQR), 7 ($|Z|>3$); có 13 dòng `< 0`.
   - **Lập luận y khoa:** Các giá trị cao (`RestingBP = 200`, `Cholesterol = 603`, `Oldpeak = 6.2`) chủ yếu rơi vào nhóm `HeartDisease = 1` (ca bệnh nặng thực tế), do đó **giữ nguyên** để không làm mất thông tin cảnh báo nhóm nguy cơ cao. Với `Oldpeak < 0`, thử nghiệm cắt `>= 0` không cải thiện CV đáng kể nên giữ nguyên dữ liệu gốc.
4. **Chuẩn hóa Z-score (`StandardScaler`):**
   $$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
   Đưa 5 biến số liên tục về trung bình $\approx 0$ và độ lệch chuẩn $\approx 1$ trên Train, bắt buộc cho các mô hình nhạy với khoảng cách và hệ số (`LogisticRegression`, `KNN`, `SVM`).
5. **Chuyển đổi biến phân loại:**
   - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` cho biến đa lớp không thứ tự (`ChestPainType`, `RestingECG`, `ST_Slope`), tránh gán số `0, 1, 2, 3` tạo thứ tự giả.
   - `OrdinalEncoder(categories=[["F", "M"], ["N", "Y"]])` cho 2 biến nhị phân (`Sex`, `ExerciseAngina`) để mã hóa gọn thành `0/1` ngay bên trong `ColumnTransformer`.

### 2.3. Kỹ thuật lập trình scikit-learn & Số liệu thực nghiệm trong NB02

| Thành phần / Kỹ thuật | Chi tiết cài đặt trong NB02 | Kết quả kiểm chứng thực tế |
|---|---|---|
| `train_test_split` | `test_size=0.20, stratify=y, random_state=42` | Train: 734 (55.31% bệnh) / Test: 184 (55.43% bệnh) |
| Thử nghiệm CV trên Train | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Thêm `Cholesterol_missing` giúp LR tăng Recall từ `0.8671` → `0.8868`, AUC `0.9221` → `0.9277`; SVM đạt Recall `0.8991`, RF đạt Recall `0.8966` |
| `ColumnTransformer` | 4 nhánh: `num` (`SimpleImputer` + `StandardScaler`), `cat` (`OneHotEncoder`), `bin` (`OrdinalEncoder`), `pass` (`passthrough`) | Đầu vào 12 cột → Đầu ra **19 đặc trưng** hoàn chỉnh, **0 NaN** |
| Tham số học được trên Train | `named_transformers_["num"].named_steps["imputer"].statistics_` | Median Train: `Age=55.00`, `RestingBP=130.00`, `Cholesterol=238.00`, `MaxHR=138.00`, `Oldpeak=0.50` |
| Tách Template vs Fitted | `clone(preprocessor_template)` lưu riêng bản chưa fit và bản đã fit | NB03 dùng `preprocessor_template.joblib` trong `Pipeline` khi chạy CV để không rò rỉ giữa các fold |

### 2.4. Danh sách tệp đầu ra từ NB02

- **Dữ liệu (`data/processed/`):**
  - `heart_clean.csv` (918 × 13): Dữ liệu sạch tầng 1.
  - `train_clean.csv` (734 × 13) & `test_clean.csv` (184 × 13): Tập Train/Test cố định theo `random_state=42` (chưa impute/scale).
  - `X_train_processed.csv` (734 × 19) & `X_test_processed.csv` (184 × 19): Ma trận đặc trưng 19 cột đã biến đổi hoàn chỉnh.
- **Mô hình tiền xử lý (`models/`):**
  - `preprocessor_template.joblib`: `ColumnTransformer` chưa fit (dùng cho CV ở NB03).
  - `preprocessor_fitted.joblib`: `ColumnTransformer` đã fit trên toàn bộ `X_train`.
- **Biểu đồ (`figures/`):**
  - `02_stratified_split.png`: Kiểm tra tỷ lệ nhãn và tỷ lệ thiếu Cholesterol giữa Tập gốc, Train và Test.
  - `02_imputation_comparison.png`: So sánh Recall & ROC-AUC giữa các phương án điền khuyết trên CV 5-Fold.
  - `02_before_after_preprocessing.png`: Phân phối `Cholesterol` trước làm sạch → sau điền Median → sau `StandardScaler`.

### 2.5. Gợi ý câu hỏi vấn đáp nhanh cho Notebook 02

- *Tại sao không điền `median` cho `Cholesterol` trên toàn bộ 918 dòng trước khi chia `train/test`?* → Vì làm vậy giá trị trung vị sẽ dùng thông tin từ tập Test, gây **rò rỉ dữ liệu (Data Leakage)**; đúng chuẩn phải đưa `SimpleImputer` vào `Pipeline` và chỉ `fit` trên tập Train.
- *Tại sao không xóa 172 dòng `Cholesterol = 0` cho nhanh?* → Trên tập Train, xóa dòng thiếu làm mất 17.57% dữ liệu và kéo tỷ lệ bệnh từ 55.31% xuống 47.93% (gây selection bias nghiêm trọng vì phần lớn ca thiếu cholesterol là người mắc bệnh).
- *Tại sao thêm cột `Cholesterol_missing`?* → Vì việc thiếu chỉ số cholesterol trong bộ dữ liệu này không hoàn toàn ngẫu nhiên (88.37% ca thiếu thuộc lớp có bệnh); thực nghiệm CV trên Train chứng minh cột cờ giúp cải thiện đồng thời Recall, F1 và ROC-AUC.
- *Tại sao dùng `OneHotEncoder` cho `ChestPainType`, `RestingECG`, `ST_Slope` thay vì gán số 0, 1, 2, 3?* → Vì các nhóm này là biến danh nghĩa (nominal); nếu gán 0, 1, 2, 3 mô hình tuyến tính/khoảng cách sẽ hiểu nhầm có quan hệ thứ tự và khoảng cách giữa chúng.
- *Vì sao không cắt bỏ các outlier như `RestingBP = 200` hay `Cholesterol = 603`?* → Vì đây là các chỉ số bệnh lý thực tế có thể gặp ở bệnh nhân tim nặng; xóa chúng đi sẽ khiến mô hình dễ bỏ sót các ca nguy kịch (tăng False Negative).

---

## Phần 3: Notebook 03 – Xây dựng & Tinh chỉnh mô hình

- **File:** [notebooks/03_xay_dung_mo_hinh.ipynb](notebooks/03_xay_dung_mo_hinh.ipynb)
- **Phụ trách chính:** Thành viên 2 (Xây dựng & Tinh chỉnh mô hình)
- **Đối chiếu yêu cầu tiểu luận:** Đáp ứng **Mục 3 (Tổng quan kỹ thuật phân lớp + 4 thuật toán: ý tưởng, input, output, các bước)** và **Mục 4 (Các bước thực hiện trên Python/scikit-learn và kết quả trên tập huấn luyện)**.

### 3.1. Kiến thức thuật toán (4 thuật toán đại diện 4 họ phương pháp)

| # | Thuật toán | Họ mô hình | Ý tưởng cốt lõi & Cơ chế | Siêu tham số trọng tâm |
|---|---|---|---|---|
| 1 | **Logistic Regression** | Tuyến tính / Xác suất | Tính xác suất $\sigma(w^T x + b) = \frac{1}{1+e^{-(w^T x + b)}}$; tối ưu Log-Loss + phạt L2 | `C` (nghịch đảo độ mạnh điều chuẩn), `class_weight` |
| 2 | **Decision Tree (CART)** | Cây quyết định (luật `if-else`) | Chia nhánh đệ quy giảm **Gini Impurity** ($1-\sum p_k^2$) hoặc **Entropy**; dễ đọc luật phân lớp nhưng dễ overfit nếu không cắt tỉa | `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf` |
| 3 | **Random Forest** | Ensemble Bagging | Kết hợp nhiều cây trên mẫu **Bootstrap** + chọn ngẫu nhiên tập con đặc trưng ($\sqrt{p}$) tại mỗi nút chia → giảm phương sai (variance) và overfitting | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |
| 4 | **SVM (RBF Kernel)** | Kernel / Lề cực đại | Tìm siêu phẳng có lề lớn nhất trong không gian ánh xạ phi tuyến $K(x_i,x_j)=\exp(-\gamma\|x_i-x_j\|^2)$ | `C` (mức phạt vi phạm lề), `gamma` (độ rộng ảnh hưởng RBF), `class_weight` |

### 3.2. Kiến thức đánh giá nội bộ & Tinh chỉnh siêu tham số

1. **Giao thức đánh giá kép trên Train (`n = 734`):**
   - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` dùng trong `GridSearchCV`.
   - `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)` (**15 lần đánh giá**) để báo cáo **`mean ± std`**, giúp kết quả so sánh trước/sau tinh chỉnh ít bị phụ thuộc một phép chia fold đơn lẻ.
   - Tập `test_clean.csv` (184 mẫu) được **khóa kín hoàn toàn** trong NB03.
2. **Chiến lược `GridSearchCV` với `refit="f1"`:**
   - Truyền từ điển nhiều độ đo (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`) và đặt **`refit="f1"`** thay vì `refit="recall"` thuần túy để tránh chọn nhầm mô hình cực đoan dự đoán lệch toàn bộ về lớp `1`.
   - Với 19 đặc trưng đầu vào sau mã hóa, $\lfloor\sqrt{19}\rfloor = \lfloor\log_2(19)\rfloor = 4$, nên ở Random Forest chỉ cần `max_features="sqrt"` để tránh lặp lại phép thử trùng.
3. **Tránh cảnh báo `FutureWarning` của `SVC(probability=True)` trong scikit-learn 1.9:**
   - Giữ `SVC(kernel="rbf")` chuẩn không bật `probability=True`; `cross_validate` và `roc_auc_score` tự động sử dụng `decision_function` để tính ROC-AUC.

### 3.3. Kết quả thực nghiệm trên tập Train (`RepeatedStratifiedKFold 5x3`)

| Mô hình | Siêu tham số tối ưu (`GridSearchCV`) | Recall (Base → Tuned) | F1 (Base → Tuned) | ROC-AUC (Base → Tuned) |
|---|---|---|---|---|
| **Logistic Regression** | `C=1.0, class_weight=None` | `0.8859 → 0.8859` | `0.8737 → 0.8737` | `0.9264 → 0.9264` |
| **Decision Tree** | `criterion='gini', max_depth=4, min_samples_leaf=10, min_samples_split=2` | `0.8078 → 0.8719` (**+0.0641**) | `0.8133 → 0.8544` (**+0.0411**) | `0.7932 → 0.9007` (**+0.1075**) |
| **Random Forest** | `n_estimators=300, max_depth=8, min_samples_leaf=4, max_features='sqrt'` | `0.9072 → 0.9138` (**cao nhất**) | `0.8796 → 0.8836` (**cao nhất**) | `0.9263 → 0.9313` (**cao nhất**) |
| **SVM (RBF)** | `C=0.5, gamma=0.1, class_weight=None` | `0.9024 → 0.9105` | `0.8754 → 0.8774` | `0.9190 → 0.9182` |

- **Điểm nhấn phân tích:**
  - **Cắt tỉa Decision Tree (Pre-pruning)** phát huy tác dụng rõ rệt: chỉ bằng cách giới hạn `max_depth=4` và `min_samples_leaf=10`, ROC-AUC tăng **+10.75%** (`0.7932 → 0.9007`) và Recall tăng **+6.41%**.
  - **Luật phân lớp trực quan từ cây quyết định (`export_text`):** Nút gốc chia ngay theo `ST_Slope_Up <= 0.50` (tách nhóm `Flat`/`Down` có nguy cơ rất cao), tiếp theo là `ChestPainType_ASY`, `MaxHR`, `Oldpeak`, `Sex` và `Age` — nhất quán hoàn toàn với các phát hiện EDA ở NB01.
  - **Random Forest** dẫn đầu đồng thời ở cả 3 thước đo trên Train CV (`Recall = 0.9138`, `F1 = 0.8836`, `ROC-AUC = 0.9313`), theo sát là **SVM (RBF)** (`Recall = 0.9105`, độ lệch chuẩn Recall thấp nhất `±0.0201`).

### 3.4. Tệp đầu ra từ NB03

- **Mô hình Pipeline đã `fit` trên toàn bộ `train_clean.csv` (`models/`):**
  - `lr_best.joblib`, `dt_best.joblib`, `rf_best.joblib`, `svm_best.joblib`.
- **Bảng kết quả CV (`data/processed/`):**
  - `cv_results_baseline.csv`, `cv_results_tuned.csv`.
- **Biểu đồ (`figures/`):**
  - `03_baseline_comparison.png`, `03_baseline_vs_tuned.png`, `03_decision_tree_rules.png`.

### 3.5. Gợi ý câu hỏi vấn đáp nhanh cho Notebook 03

- *Tại sao Decision Tree baseline lại thấp hơn nhiều so với sau khi tinh chỉnh?* → Vì mặc định `max_depth=None` cho phép cây mọc sâu đến khi mọi nút lá thuần khiết, học thuộc cả nhiễu trên tập train (overfitting). Cắt tỉa bằng `max_depth=4` và `min_samples_leaf=10` giúp cây tổng quát hóa tốt hơn hẳn (+10.75% ROC-AUC).
- *Random Forest khắc phục nhược điểm gì của Decision Tree?* → Giảm phương sai (variance) nhờ huấn luyện 300 cây trên các mẫu bootstrap khác nhau và lấy ngẫu nhiên $\sqrt{p}$ đặc trưng ở mỗi nút chia, rồi tổng hợp kết quả.
- *Tại sao SVM (RBF) và Logistic Regression bắt buộc phải chuẩn hóa `StandardScaler` còn Decision Tree/Random Forest thì không?* → Vì SVM (RBF) dựa trên khoảng cách Euclidean $\|x_i - x_j\|^2$ và LR dùng điều chuẩn L2 trên trọng số $w$, nếu không chuẩn hóa thì biến có biên độ lớn (như Cholesterol) sẽ chi phối hoàn toàn; còn cây quyết định chỉ chia ngưỡng từng biến độc lập.
- *Tại sao dùng `refit="f1"` trong `GridSearchCV` dù bài toán ưu tiên Recall?* → Vì `refit="recall"` đơn lẻ có thể ưu tiên cấu hình dự đoán gần như mọi ca đều là bệnh (Recall ~100% nhưng Precision rất thấp); dùng `F1` giữ cân bằng giữa Recall và Precision trong quá trình chọn siêu tham số.

---

## Phần 4: Notebook 04 – Đánh giá, So sánh & Phân tích kết quả

- **File:** [notebooks/04_danh_gia_va_so_sanh.ipynb](notebooks/04_danh_gia_va_so_sanh.ipynb)
- **Phụ trách chính:** Thành viên 3 (Đánh giá & Tổng hợp)
- **Đối chiếu yêu cầu tiểu luận:** Đáp ứng phần kết quả và phân tích kết quả trong **Mục 4**, kèm tổng kết, hạn chế và hướng phát triển.

### 4.1. Kiến thức đánh giá mô hình phân lớp y khoa

1. **Ma trận nhầm lẫn (Confusion Matrix) & 4 giá trị cốt lõi:**
   - **TP (True Positive):** Người bệnh được dự đoán đúng là có bệnh.
   - **FN (False Negative – Bỏ sót bệnh):** Người bệnh bị dự đoán nhầm là bình thường (**nguy hiểm nhất trong sàng lọc y khoa**).
   - **FP (False Positive – Báo động nhầm):** Người bình thường bị cảnh báo có bệnh (gây lo âu, tốn thêm xét nghiệm kiểm chứng nhưng ít nguy hiểm hơn FN).
   - **TN (True Negative):** Người bình thường được dự đoán đúng.
2. **Các thước đo chuẩn:**
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \quad \text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
3. **Đường cong ROC & Precision–Recall:**
   - **ROC (Receiver Operating Characteristic):** Trục hoành $\text{FPR} = \frac{FP}{FP+TN}$, trục tung $\text{TPR (Recall)} = \frac{TP}{TP+FN}$ khi thay đổi ngưỡng quyết định. **ROC-AUC** đo khả năng xếp hạng đúng ca dương cao hơn ca âm.
   - **Precision–Recall Curve & AP (Average Precision):** Trực quan hóa sự đánh đổi giữa Precision và Recall theo ngưỡng phân loại.
   - **Lưu ý kỹ thuật cho SVM:** Khi `SVC` không bật `probability=True` (tránh `FutureWarning` của scikit-learn 1.9), hàm helper `get_continuous_scores()` tự động lấy `decision_function(X)` để tính `roc_auc_score`, `roc_curve` và `precision_recall_curve` đồng nhất với `predict_proba[:, 1]` của 3 mô hình còn lại.
4. **Permutation Importance (Tầm quan trọng hoán vị):**
   - Xáo trộn ngẫu nhiên giá trị của từng đặc trưng trong 12 cột đầu vào trên tập Test (`n_repeats=30`) và đo mức giảm **ROC-AUC**.
   - Ưu điểm vượt trội: áp dụng đồng nhất cho mọi mô hình (kể cả mô hình phi tuyến như SVM RBF) và đánh giá ngay trên **đặc trưng gốc** (như `ST_Slope`, `ChestPainType`) thay vì bị tách lẻ sau One-Hot Encoding.

### 4.2. Kết quả thực nghiệm trên tập Test độc lập (`n = 184`: 102 có bệnh / 82 không bệnh)

| Mô hình | Test Accuracy | Test Precision | **Test Recall** | Test F1 | Test ROC-AUC | FN (Bỏ sót) | FP (Báo nhầm) |
|---|---|---|---|---|---|---|---|
| **Random Forest** | 0.8859 | 0.8716 | **0.9314** | 0.9005 | 0.9316 | **7** | 14 |
| **SVM (RBF)** | **0.8967** | **0.9029** | 0.9118 | **0.9073** | **0.9413** | 9 | **10** |
| **Logistic Regression** | 0.8913 | 0.8868 | 0.9216 | 0.9038 | 0.9338 | 8 | 12 |
| **Decision Tree** | 0.7935 | 0.8200 | 0.8039 | 0.8119 | 0.8613 | 20 | 18 |

- **Kiểm tra Overfitting (`Train` vs `Test`):**
  - **Logistic Regression:** Gap AUC `+0.0020` (`0.9358 → 0.9338`) — không overfit, tổng quát hóa rất tốt.
  - **SVM (RBF):** Gap AUC `+0.0053` (`0.9466 → 0.9413`) — không overfit, cân bằng tốt nhất.
  - **Random Forest:** Gap AUC `+0.0468` (`0.9784 → 0.9316`), Gap Recall `+0.0169` (`0.9483 → 0.9314`) — có khớp sát Train nhẹ nhưng vẫn đạt Recall cao nhất trên Test.
  - **Decision Tree:** Gap AUC `+0.0781` (`0.9394 → 0.8613`) — cây đơn nhạy cảm hơn với dữ liệu mới.

### 4.3. Kết quả phân tích đặc trưng, lỗi False Negative & Đánh đổi ngưỡng

1. **Permutation Importance trên Test (`scoring="roc_auc"`, `n_repeats=30`):**
   - **SVM (RBF):** `ST_Slope` (`0.0968`), `Oldpeak` (`0.0233`), `ChestPainType` (`0.0167`), `Sex` (`0.0127`), `Cholesterol_missing` (`0.0101`), `RestingBP` (`0.0082`).
   - **Random Forest:** `ST_Slope` (`0.1184`), `ChestPainType` (`0.0255`), `Sex` (`0.0141`), `Cholesterol_missing` (`0.0120`), `ExerciseAngina` (`0.0081`), `Oldpeak` (`0.0063`).
   - Kết quả khẳng định đặc trưng tạo mới `Cholesterol_missing` ở NB02 thực sự đóng góp thực chất vào hiệu năng dự đoán trên tập Test.
2. **Phân tích các ca False Negative:**
   - Random Forest bỏ sót **7/102** ca bệnh; SVM RBF bỏ sót **9/102** ca; có **4 ca bị cả 3 mô hình (RF, SVM, LR) bỏ sót**.
   - Đặc điểm chung của các ca bị bỏ sót: phần lớn mang tổ hợp chỉ số bề ngoài "lành tính" (`ST_Slope = Up`, không đau ngực kiểu `ASY`, `ExerciseAngina = N`, `Oldpeak = 0`), hoặc có một ca ranh giới (`index 121` được RF chấm `Prob_RF = 0.488`, ngay sát ngưỡng `0.50`).
3. **Đánh đổi Precision–Recall theo ngưỡng (Threshold Tuning trên Random Forest):**
   - Ngưỡng `0.50` (mặc định): `Recall = 0.9314`, `Precision = 0.8716`, `F1 = 0.9005` (`7 FN, 14 FP`).
   - Hạ xuống `0.45`: bắt thêm ca ranh giới (`6 FN`), `Recall = 0.9412`, `Precision = 0.8421`.
   - Hạ xuống `0.35`: `Recall = 0.9608` (chỉ còn **4 FN** — đúng 4 ca khó nhất), `Precision = 0.8033`, `F1 = 0.8750` (`24 FP`).
   - Tăng lên `0.60`: `Precision = 0.9368`, `F1 = 0.9036`, nhưng `Recall` tụt về `0.8725` (`13 FN`).

### 4.4. Tệp đầu ra từ NB04

- **Bảng tổng hợp kết quả (`data/processed/`):** `test_evaluation_summary.csv`.
- **Biểu đồ (`figures/`):**
  - `04_test_metrics_comparison.png`, `04_confusion_matrices.png`, `04_roc_and_pr_curves.png`, `04_overfitting_check.png`, `04_permutation_importance.png`, `04_rf_lr_feature_effects.png`, `04_threshold_tradeoff.png`.

### 4.5. Gợi ý câu hỏi vấn đáp nhanh cho Notebook 04

- *Nên chọn mô hình nào làm mô hình tốt nhất và vì sao?* → Tùy ưu tiên lâm sàng: nếu ưu tiên tối đa **Recall** để sàng lọc không bỏ sót bệnh nhân thì chọn **Random Forest** (`Recall = 0.9314`, chỉ 7 FN); nếu ưu tiên hiệu năng tổng thể ổn định, ít overfitting và **ROC-AUC/F1 cao nhất** thì chọn **SVM (RBF)** (`AUC = 0.9413`, `F1 = 0.9073`, `Accuracy = 0.8967`).
- *Tại sao dùng `permutation_importance` trên `Pipeline` thay vì chỉ xem `feature_importances_` của Random Forest?* → Vì `feature_importances_` (Gini importance) chỉ có ở mô hình cây, thiên vị biến nhiều giá trị và tính trên 19 cột sau One-Hot; còn `permutation_importance` trên `Pipeline` áp dụng được cho cả SVM và đo trực tiếp đóng góp trên 12 cột lâm sàng gốc.
- *Nếu hạ ngưỡng phân loại từ `0.50` xuống `0.35` thì được gì và mất gì?* → Giảm số ca bỏ sót bệnh (FN giảm từ 7 xuống 4, Recall tăng từ 93.14% lên 96.08%), nhưng đánh đổi bằng việc tăng cảnh báo nhầm (FP tăng từ 14 lên 24, Precision giảm từ 87.16% xuống 80.33%).
- *Những hạn chế lớn nhất của mô hình hiện tại là gì?* → Dữ liệu gộp từ 5 nguồn nước ngoài khác nhau, ~18.7% thiếu `Cholesterol` (tập trung chủ yếu ở ca bệnh), quy mô 918 mẫu còn nhỏ và chưa kiểm chứng độc lập trên bệnh nhân thực tế (External Validation); mô hình chỉ phục vụ học thuật, không thay thế bác sĩ.
