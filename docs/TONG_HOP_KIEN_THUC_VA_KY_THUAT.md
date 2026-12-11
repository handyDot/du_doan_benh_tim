# TỔNG HỢP KIẾN THỨC VÀ KỸ THUẬT TRIỂN KHAI THEO TỪNG NOTEBOOK

> Tài liệu sống (living documentation) tổng hợp toàn bộ **kiến thức nền tảng** (toán học, thống kê, khai phá dữ liệu, y khoa) và **kỹ thuật lập trình Python/scikit-learn** áp dụng trong từng notebook của dự án **Dự đoán nguy cơ mắc bệnh tim**.  
> **Nguyên tắc duy trì:** Mỗi khi khởi tạo mới hoặc chỉnh sửa bất kỳ notebook nào (`01` → `04`), tài liệu này sẽ được cập nhật đồng bộ theo trạng thái mới nhất của notebook đó.

---

## Nhật ký cập nhật theo Notebook

| Notebook | Trạng thái | Lần cập nhật gần nhất | Ghi chú |
|---|---|---|---|
| [01_gioi_thieu_va_EDA.ipynb](notebooks/01_gioi_thieu_va_EDA.ipynb) | Đã hoàn thành & chạy kiểm chứng | 11/12/2026 | Hoàn thành 29 cells (tổng quan, từ điển dữ liệu, EDA, xuất đủ 6 biểu đồ `01_*.png`, cập nhật đề xuất bỏ `StandardScaler` cho Decision Tree) |
| [02_tien_xu_ly.ipynb](notebooks/02_tien_xu_ly.ipynb) | Đã hoàn thành & chạy kiểm chứng | 11/12/2026 | Hoàn thành 21 cells (làm sạch 2 tầng, chia phân tầng 80/20, thử nghiệm trên Decision Tree, bỏ `StandardScaler` giữ đơn vị thực, xuất dữ liệu & `joblib`) |
| [03_xay_dung_mo_hinh.ipynb](notebooks/03_xay_dung_mo_hinh.ipynb) | Đã hoàn thành & chạy kiểm chứng | 11/12/2026 | Hoàn thành 22 cells cho **1 thuật toán Decision Tree**: Baseline vs Pre-pruning vs Post-pruning (`ccp_alpha`), ảnh cây tối giản tiếng Việt kèm `%` độ tin cậy, thống nhất xuất `dt_best.joblib = Post-pruned` |
| [04_danh_gia_va_so_sanh.ipynb](notebooks/04_danh_gia_va_so_sanh.ipynb) | Đã hoàn thành & chạy kiểm chứng | 11/12/2026 | Hoàn thành 20 cells: đánh giá 3 biến thể Decision Tree trên Test (`n = 184`) theo `%`, đối chiếu CV, kiểm tra overfitting, phân tích 11 ca FN theo nút lá & minh họa Threshold tuning |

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
- **Đối chiếu yêu cầu tiểu luận:** Đáp ứng đầy đủ **Mục 2.1 (Kỹ thuật lấy mẫu dữ liệu)** và **Mục 2.2 (Làm sạch dữ liệu: thiếu/sai kiểu, nhiễu, chuẩn hóa/giữ nguyên thang đo, chuyển đổi giá trị)**.

### 2.1. Kiến thức phương pháp luận: Quy trình làm sạch 2 tầng & Chống Data Leakage

**Rò rỉ dữ liệu (Data Leakage)** xảy ra khi thông tin từ tập kiểm thử (`Test`) vô tình lọt vào quá trình huấn luyện hoặc biến đổi dữ liệu trên tập huấn luyện (`Train`), làm kết quả đánh giá bị lạc quan giả tạo. Để loại bỏ hoàn toàn rủi ro này, NB02 chia việc làm sạch thành 2 tầng rạch ròi:

1. **Tầng 1 – Làm sạch theo quy tắc cố định (trước khi chia `train/test`):**
   - Chỉ thao tác dựa trên giá trị độc lập của từng dòng, **không** tính toán thống kê tổng hợp (`mean`, `median`, `std`, phân vị) từ toàn bộ 918 dòng:
     - Chuẩn hóa khoảng trắng chuỗi (`str.strip()`), kiểm tra trùng lặp (0 dòng).
     - Tạo cột cờ nhị phân `Cholesterol_missing` (`1` nếu `Cholesterol == 0`, `0` nếu ngược lại).
     - Chuyển `Cholesterol == 0` (172 dòng) và `RestingBP == 0` (1 dòng) thành `NaN`.
     - Kiểm tra ngoại lai (IQR & Z-score) sau khi đã bỏ giá trị `0` giả mạo, kết hợp lập luận y khoa để quyết định giữ/loại.
2. **Tầng 2 – Làm sạch & Biến đổi học tham số (sau khi chia `train/test`, nằm trong `Pipeline`):**
   - Mọi bộ biến đổi học tham số (`SimpleImputer`, `KNNImputer`, `OneHotEncoder`, `OrdinalEncoder`) chỉ được **`fit` trên `X_train`** (hoặc trên từng fold train của Cross-Validation), rồi mới **`transform`** trên `X_test`.
   - **Cảnh báo bẫy phổ biến:** Không dùng *"điền trung vị theo nhóm nhãn `HeartDisease`"* cho mô hình dự đoán, vì ở tập Test và trong thực tế bệnh nhân mới chưa có nhãn `HeartDisease`.

### 2.2. Kiến thức kỹ thuật lấy mẫu, điền khuyết, lý do bỏ `StandardScaler` & mã hóa

1. **Kỹ thuật lấy mẫu (Sampling):**
   - **Stratified Train/Test Split (80/20, `random_state=42`):** Chia 918 mẫu thành **734 mẫu Train** và **184 mẫu Test** sao cho tỷ lệ `HeartDisease = 1` được bảo toàn đồng đều (Toàn bộ: **55.34%**, Train: **55.31%**, Test: **55.43%**).
   - **Stratified K-Fold ($k = 5$):** Chia tập Train thành 5 fold giữ nguyên tỷ lệ lớp, giúp ước lượng hiệu năng ổn định (mean ± std) trên bộ dữ liệu cỡ vừa/nhỏ.
2. **Xử lý thiếu dữ liệu & Selection Bias:**
   - Nếu chọn **xóa dòng thiếu (`dropna`)**: Tập Train tụt từ 734 xuống 605 mẫu (mất **17.57%** dữ liệu), đồng thời tỷ lệ bệnh `HeartDisease = 1` giảm mạnh từ **55.31% xuống 47.93%** — gây **lệch chọn mẫu (selection bias)** nghiêm trọng vì phần lớn ca `Cholesterol = 0` là người mắc bệnh tim.
   - So sánh `SimpleImputer(strategy="median")` (có/không cờ `Cholesterol_missing`) và `KNNImputer(n_neighbors=5)` (tạm scale trước khi tìm láng giềng rồi giữ nguyên đơn vị gốc, hoặc đánh giá trực tiếp trên **Decision Tree**).
3. **Phát hiện & Xử lý ngoại lai (Outliers):**
   - Sau khi chuyển `0 -> NaN`, số điểm vượt ngưỡng trên toàn tập: `Age`: 0; `RestingBP`: 27 (IQR) / 7 ($|Z|>3$); `Cholesterol`: 23 (IQR) / 8 ($|Z|>3$); `MaxHR`: 2 (IQR) / 1 ($|Z|>3$); `Oldpeak`: 16 (IQR) / 7 ($|Z|>3$, 13 dòng `< 0`).
   - **Lập luận y khoa & tính chất cây quyết định:** Các giá trị cao (`RestingBP = 200`, `Cholesterol = 603`, `Oldpeak = 6.2`) chủ yếu rơi vào nhóm `HeartDisease = 1` nên **giữ nguyên**; hơn nữa Cây quyết định chia theo ngưỡng thứ tự nên rất bền vững với ngoại lai ở đuôi phân phối.
4. **Vì sao bỏ `StandardScaler` cho Cây quyết định:**
   - Cây quyết định chỉ xét các bất đẳng thức đơn biến $x_j \le t$ tại từng nút chia, nên **bất biến với phép biến đổi đơn điệu** (co giãn tuyến tính $x' = \frac{x-\mu}{\sigma}$ không làm thay đổi thứ tự sắp xếp và cấu trúc chia nhánh của cây).
   - **Lợi ích khi bỏ `StandardScaler`:** Các luật `IF-ELSE` rút ra từ cây ở NB03 giữ nguyên **đơn vị y khoa thực tế** (tuổi, mm Hg, mg/dl, nhịp tim bpm, độ chênh ST mm) thay vì giá trị Z-score trừu tượng.
5. **Chuyển đổi biến phân loại:**
   - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` cho biến đa lớp không thứ tự (`ChestPainType`, `RestingECG`, `ST_Slope`), vì `DecisionTreeClassifier` trong `scikit-learn` chưa nhận trực tiếp giá trị chuỗi.
   - `OrdinalEncoder(categories=[["F", "M"], ["N", "Y"]])` cho 2 biến nhị phân (`Sex`, `ExerciseAngina`) để mã hóa gọn thành `0/1` ngay bên trong `ColumnTransformer`.

### 2.3. Kỹ thuật lập trình scikit-learn & Số liệu thực nghiệm trong NB02

| Thành phần / Kỹ thuật | Chi tiết cài đặt trong NB02 | Kết quả kiểm chứng thực tế |
|---|---|---|
| `train_test_split` | `test_size=0.20, stratify=y, random_state=42` | Train: 734 (55.31% bệnh) / Test: 184 (55.43% bệnh) |
| Thử nghiệm CV trên Train (Decision Tree) | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Thêm `Cholesterol_missing` giúp `DT (Pruned d=4)` tăng Recall `0.8820 → 0.8869`, F1 `0.8595 → 0.8646` (tương đương `KNNImputer` `0.8646` và giữ `Oldpeak` gốc không giảm hiệu năng) |
| `ColumnTransformer` (không `StandardScaler`) | 4 nhánh: `num` (`SimpleImputer(strategy="median")`), `cat` (`OneHotEncoder`), `bin` (`OrdinalEncoder`), `pass` (`passthrough`) | Đầu vào 12 cột → Đầu ra **19 đặc trưng**, **0 NaN**; giữ nguyên đơn vị gốc (`Age`: 29–77, `RestingBP`: 92–200, `Cholesterol`: 85–603, `MaxHR`: 60–202, `Oldpeak`: -2.6–5.6) |
| Tham số học được trên Train | `named_transformers_["num"].statistics_` | Median Train: `Age=55.00`, `RestingBP=130.00`, `Cholesterol=238.00`, `MaxHR=138.00`, `Oldpeak=0.50` |
| Tách Template vs Fitted | `clone(preprocessor_template)` lưu riêng bản chưa fit và bản đã fit | NB03 dùng `preprocessor_template.joblib` trong `Pipeline` khi chạy CV để không rò rỉ giữa các fold |

### 2.4. Danh sách tệp đầu ra từ NB02

- **Dữ liệu (`data/processed/`):** `heart_clean.csv` (918 × 13), `train_clean.csv` (734 × 13), `test_clean.csv` (184 × 13), `X_train_processed.csv` (734 × 19), `X_test_processed.csv` (184 × 19).
- **Mô hình tiền xử lý (`models/`):** `preprocessor_template.joblib` (chưa fit), `preprocessor_fitted.joblib` (fit trên toàn bộ Train).
- **Biểu đồ (`figures/`):** `02_stratified_split.png`, `02_imputation_comparison.png`, `02_before_after_preprocessing.png`.

### 2.5. Gợi ý câu hỏi vấn đáp nhanh cho Notebook 02

- *Tại sao dự án này không dùng `StandardScaler` ở bước chuẩn hóa?* → Vì thuật toán áp dụng là Cây quyết định (CART), vốn chia nhánh dựa trên ngưỡng thứ tự từng biến nên bất biến với phép co giãn thang đo; giữ nguyên thang đo gốc giúp luật `IF-ELSE` giữ đúng đơn vị lâm sàng.
- *Tại sao không điền `median` cho `Cholesterol` trên toàn bộ 918 dòng trước khi chia `train/test`?* → Để tránh **rò rỉ dữ liệu (Data Leakage)**; phải đặt `SimpleImputer` trong `Pipeline` và chỉ `fit` trên tập Train.
- *Tại sao không xóa 172 dòng `Cholesterol = 0`?* → Làm mất 17.57% dữ liệu Train và gây lệch tỷ lệ nhãn từ 55.31% xuống 47.93% (selection bias).
- *Tại sao thêm cột `Cholesterol_missing`?* → Vì 88.37% ca thiếu cholesterol thuộc lớp có bệnh tim; biến cờ giúp cây phân nhánh khai thác trực tiếp tín hiệu thiếu dữ liệu này.

---

## Phần 3: Notebook 03 – Xây dựng & Tinh chỉnh Cây quyết định

- **File:** [notebooks/03_xay_dung_mo_hinh.ipynb](notebooks/03_xay_dung_mo_hinh.ipynb)
- **Phụ trách chính:** Thành viên 2 (Xây dựng & Tinh chỉnh mô hình)
- **Đối chiếu yêu cầu tiểu luận:** Đáp ứng **Mục 3 (Tổng quan kỹ thuật phân lớp + thuật toán Cây quyết định: ý tưởng, input, output, các bước)** và **Mục 4 (Các bước thực hiện trên Python/scikit-learn và kết quả trên tập huấn luyện)**.

### 3.1. Kiến thức chuyên sâu thuật toán Cây quyết định (CART)

- **Ý tưởng:** Phân hoạch đệ quy không gian đặc trưng thành các vùng hình chữ nhật song song trục tọa độ bằng các phép thử nhị phân $x_j \le t$. Tại mỗi nút, chọn cặp $(j, t)$ làm **giảm độ hỗn tạp (Impurity Reduction)** lớn nhất.
- **Hai hàm đo độ hỗn tạp phổ biến:**
  - **Gini Impurity:** $G(D) = 1 - \sum_{k=1}^{C} p_k^2$ (nhanh hơn, mặc định trong CART).
  - **Entropy & Information Gain:** $H(D) = -\sum_{k=1}^{C} p_k \log_2 p_k$, $\text{IG}(D, A) = H(D) - \sum_v \frac{|D_v|}{|D|} H(D_v)$.
- **Input:** Tập huấn luyện $(X, y)$ gồm 19 đặc trưng (biến số giữ nguyên đơn vị gốc + biến phân loại đã mã hóa) và nhãn $y \in \{0, 1\}$.
- **Output:** Cấu trúc cây nhị phân gồm các nút quyết định, tập luật `IF ... THEN ...`, xác suất và nhãn dự đoán tại các nút lá.
- **Các bước thực hiện:** (1) Bắt đầu từ nút gốc; (2) Duyệt mọi đặc trưng và ngưỡng chia để tối đa hóa độ giảm Gini/Entropy; (3) Tách nút con trái/phải và lặp đệ quy; (4) Dừng khi đạt tiêu chí dừng (nút thuần khiết hoặc điều kiện cắt tỉa); (5) Cắt tỉa để chống overfitting.

### 3.2. Ba chiến lược cấu hình Cây quyết định & Kỹ thuật cắt tỉa

1. **Cây mặc định – Unpruned Baseline (`max_depth=None`):** Cho phép cây phát triển tự do đến thuần khiết, làm mốc minh họa hiện tượng **overfitting**.
2. **Tiền cắt tỉa – Pre-pruning (`GridSearchCV`, `refit="f1"`):** Giới hạn kích thước cây ngay lúc mọc thông qua `criterion` (`gini` / `entropy`), `max_depth`, `min_samples_split`, `min_samples_leaf`, kết hợp `class_weight` (`None` / `"balanced"` để ưu tiên **Recall**).
3. **Hậu cắt tỉa – Post-pruning (Minimal Cost-Complexity Pruning, `ccp_alpha`):**
   - Cho cây mọc đầy đủ rồi cắt bỏ dần các nhánh yếu theo hàm chi phí:
     $$R_\alpha(T) = R(T) + \alpha |T|$$
     trong đó $R(T)$ là tổng độ hỗn tạp ở các nút lá, $|T|$ là số nút lá và $\alpha = \text{ccp\_alpha} \ge 0$ điều chỉnh mức phạt độ phức tạp.
   - Dùng `clf.cost_complexity_pruning_path(X_train_proc, y_train)` lấy chuỗi `ccp_alphas`, chạy CV để chọn `ccp_alpha` tối ưu.

### 3.3. Kết quả thực nghiệm trên tập Train (`RepeatedStratifiedKFold 5x3`)

| Biến thể Cây quyết định | Cấu hình tối ưu | Độ sâu | Số nút lá | CV Accuracy | CV Recall | CV F1 | CV ROC-AUC |
|---|---|---|---|---|---|---|---|
| **1. Baseline (Unpruned)** | `max_depth=None, min_samples_leaf=1` | 12 | 107 | `79.56% ± 4.65%` | `80.95% ± 4.43%` | `81.43% ± 4.17%` | `79.40% ± 4.81%` |
| **2. Pre-pruned (`GridSearchCV`)** | `criterion='gini', max_depth=4, min_samples_leaf=10, min_samples_split=2, class_weight=None` | 4 | 15 | `83.51% ± 3.46%` | **`87.19% ± 5.24%`** | `85.41% ± 2.95%` | **`90.03% ± 3.12%`** |
| **3. Post-pruned (`ccp_alpha`)** | `ccp_alpha=0.010309` (chọn từ 53 ứng viên) | **3** | **5** | **`83.88% ± 3.07%`** | `86.87% ± 5.94%` | **`85.61% ± 2.68%`** | `89.04% ± 3.25%` |

- **Điểm nhấn phân tích:**
  - Cây mặc định mọc tới **12 tầng, 107 nút lá** để đạt `Train Recall = 100.00%`, `Train F1 = 100.00%` nhưng CV tụt xuống `ROC-AUC = 79.40%` (overfitting nặng).
  - **Pre-pruning** giảm còn **4 tầng, 15 nút lá** giúp CV ROC-AUC tăng **+10.63%** (`79.40% → 90.03%`) và CV Recall tăng **+6.24%** (`80.95% → 87.19%`).
  - **Post-pruning (`ccp_alpha = 0.0103`)** rút gọn còn đúng **3 tầng, 5 nút lá**, tạo ra bộ luật cực kỳ cô đọng với đơn vị y khoa thực:
    - Nếu `ST_Slope != Up` (`Flat`/`Down`) → **Có bệnh (1)**.
    - Nếu `ST_Slope == Up` & `ChestPainType != ASY` → **Bình thường (0)**.
    - Nếu `ST_Slope == Up` & `ChestPainType == ASY`: `Oldpeak <= 0.45` mm → **Bình thường (0)**; `Oldpeak > 0.45` mm → **Có bệnh (1)**.
  - Ở cây Pre-pruned (`max_depth=4`), các ngưỡng lâm sàng cụ thể cũng xuất hiện rõ ràng (`MaxHR <= 136.50`, `Oldpeak <= 0.25`, `Age <= 64.50`, `MaxHR <= 147.50`, `Age <= 56.50`, `Oldpeak <= 0.45`, `MaxHR <= 132.50`).
  - **Kỹ năng đọc biểu đồ cây `plot_tree` khi trình bày:** NB03 dùng `plot_tree(..., impurity=False, proportion=False)` cùng nhãn tiếng Việt (`ST dốc lên (Up)`, `Đau ngực ASY`, `Chênh xuống ST (mm)`, `Nhịp tim max (bpm)`, `Tuổi (năm)`, `Thiếu Cholesterol`...) và chỉnh lại text từng ô để hiển thị trực tiếp **số ca thực tế + `%` độ tin cậy** (ví dụ `300 ca (Khỏe 27 | Bệnh 273) / Kết luận: Bệnh (91.0%)`), bỏ hẳn `gini` và số thập phân rối mắt.

### 3.4. Tệp đầu ra từ NB03

- **Mô hình (`models/`):** `dt_baseline.joblib`, `dt_prepruned.joblib`, `dt_postpruned.joblib`, `dt_best.joblib`.
- **Bảng CV (`data/processed/`):** `cv_results_dt.csv`.
- **Biểu đồ (`figures/`):** `03_max_depth_curve.png`, `03_ccp_alpha_pruning.png`, `03_dt_variants_cv_comparison.png`, `03_dt_prepruned_tree.png`, `03_dt_postpruned_tree.png`.

### 3.5. Gợi ý câu hỏi vấn đáp nhanh cho Notebook 03

- *Gini Impurity và Entropy khác nhau thế nào?* → Đều đo độ hỗn tạp của nút (bằng 0 khi thuần khiết, cực đại khi 50/50); Gini dùng bình phương xác suất nên tính nhanh hơn logarit của Entropy, thực tế thường cho cây tương đồng.
- *Phân biệt Tiền cắt tỉa (Pre-pruning) và Hậu cắt tỉa (Post-pruning)?* → Pre-pruning chặn cây mọc sâu sớm bằng `max_depth`, `min_samples_leaf` (nhanh nhưng có thể dừng sớm trước một phép chia tốt ở tầng sau); Post-pruning cho cây mọc đủ rồi tỉa ngược các nhánh ít hiệu quả dựa trên `ccp_alpha` (ổn định hơn nhưng tốn công hơn).
- *Ý nghĩa của `class_weight="balanced"` trong Cây quyết định?* → Tự động tăng trọng số cho lớp thiểu số / lớp cần ưu tiên, giúp hàm Gini/Entropy phạt nặng hơn khi phân loại sai lớp đó.
- *Tại sao trên biểu đồ cây có những cặp nút lá anh em cùng ra một nhãn dự đoán (`Có bệnh` hoặc `Bình thường`)?* → Vì phép chia đó vẫn làm giảm độ hỗn tạp Gini và tách ra các mức **xác suất nguy cơ** khác nhau (ví dụ `99.4%` vs `86.0%` bình thường), giúp cải thiện ROC-AUC và hỗ trợ điều chỉnh ngưỡng quyết định ở NB04.

---

## Phần 4: Notebook 04 – Đánh giá, So sánh biến thể Cây quyết định & Phân tích kết quả

- **File:** [notebooks/04_danh_gia_va_so_sanh.ipynb](notebooks/04_danh_gia_va_so_sanh.ipynb)
- **Phụ trách chính:** Thành viên 3 (Đánh giá & Tổng hợp)
- **Đối chiếu yêu cầu tiểu luận:** Đáp ứng phần kết quả và phân tích kết quả trong **Mục 4**, kèm tổng kết, hạn chế và hướng phát triển.

### 4.1. Kiến thức đánh giá & Theo dõi nhánh luật Cây quyết định

1. **Đánh giá 3 biến thể trên tập Test độc lập (`n = 184`: 102 có bệnh / 82 không bệnh):** Accuracy, Precision, **Recall (ưu tiên cao nhất)**, F1, ROC-AUC, Confusion Matrix, đường cong ROC và Precision–Recall.
2. **Định lượng Overfitting trước & sau cắt tỉa:** So sánh khoảng cách `Gap = Train - Test` cho Recall, F1 và ROC-AUC.
3. **Truy vết False Negative theo nút lá (`tree.apply()`):** Thay vì chỉ liệt kê dòng lỗi, `apply()` trả về ID nút lá của từng bệnh nhân để biết chính xác họ đã đi qua luật `IF-ELSE` nào trước khi bị phân loại sai.
4. **Threshold Tuning trên Cây quyết định:** Vì xác suất dự đoán tại mỗi nút lá là tỷ lệ lớp tại nút lá đó, đường biến thiên Precision–Recall theo ngưỡng có dạng **bậc thang rời rạc** (khác với đường trơn của Logistic Regression hay Random Forest nhiều cây).

### 4.2. Kết quả thực nghiệm trên tập Test độc lập (`n = 184`)

| Biến thể Cây quyết định | Độ sâu | Số nút lá | Test Accuracy | Test Precision | **Test Recall** | Test F1 | Test ROC-AUC | FN (Bỏ sót) | FP |
|---|---|---|---|---|---|---|---|---|---|
| **1. Baseline (Unpruned)** | 12 | 107 | 73.91% | 78.12% | 73.53% | 75.76% | 73.96% | 27 | 21 |
| **2. Pre-pruned (`GridSearchCV`)** | 4 | 15 | 79.35% | **82.00%** | 80.39% | 81.19% | 86.13% | 20 | **18** |
| **3. Post-pruned (`ccp_alpha = 0.0103`)** | **3** | **5** | **80.43%** | 78.45% | **89.22%** | **83.49%** | **86.88%** | **11** | 25 |

- **Kiểm tra Overfitting (`Train` vs `Test`):**
  - **Baseline:** `Gap Recall = +26.47%` (`100.00% → 73.53%`), `Gap AUC = +26.04%` (`100.00% → 73.96%`) — overfitting nghiêm trọng.
  - **Pre-pruned:** `Gap Recall = +6.56%`, `Gap F1 = +6.29%`, `Gap AUC = +7.81%`.
  - **Post-pruned (`ccp_alpha`):** `Gap Recall = +3.14%`, `Gap F1 = +3.72%`, `Gap AUC = +2.92%` — thu hẹp khoảng cách Train–Test rõ rệt.
- **Lưu ý diễn giải khoa học:** Trên Repeated CV (5×3), Pre-pruned và Post-pruned cho hiệu năng tương đương nhau; chênh lệch 9 ca trên 102 ca bệnh ở tập Test nhiều khả năng do dao động mẫu của tập Test nhỏ (184 mẫu). Nhóm thống nhất chọn **Post-pruned (`dt_best.joblib`)** ngay từ CV vì hai cây tương đương nhưng cây 5 nút lá gọn nhẹ và dễ diễn giải lâm sàng nhất.

### 4.3. Kết quả phân tích đặc trưng, lỗi False Negative & Đánh đổi ngưỡng

1. **Đặc trưng quan trọng nhất:**
   - Trên cây **Post-pruned** (5 nút lá), toàn bộ quyết định dựa vào 3 đặc trưng với Gini Importance: `ST_Slope_Up` (**0.7827**), `ChestPainType_ASY` (**0.1630**), `Oldpeak` (**0.0543**).
   - Trên cây **Pre-pruned** (15 nút lá) và `permutation_importance` trên Test, `ST_Slope`, `ChestPainType`, `Oldpeak`, `MaxHR`, `Sex`, `Age` và `Cholesterol_missing` là các yếu tố đóng góp chính.
2. **Phân tích 11 ca False Negative của Post-pruned (`Leaf_Post`):**
   - **6 ca ở nút lá `Leaf 7`** (`Prob_Post = 27.1%`): thỏa mãn `ST_Slope = Up` & `ChestPainType = ASY` & `Oldpeak <= 0.45` mm (trong đó có nhiều ca thiếu `Cholesterol`, `ExerciseAngina = Y` hoặc `MaxHR` thấp nhưng cây 5 nút lá đã tỉa bỏ các nhánh sâu hơn).
   - **5 ca ở nút lá `Leaf 5`** (`Prob_Post = 5.7%`): thỏa mãn `ST_Slope = Up` & `ChestPainType != ASY` (`NAP`, `ATA`, `TA`).
3. **Minh họa đánh đổi Precision–Recall theo ngưỡng (Threshold Tuning trên Pre-pruned — chỉ minh họa, không dùng để chọn ngưỡng từ Test):**
   - Từ `20%` đến `40%`: `Recall = 92.16%` (**chỉ 8 ca FN**), `Precision = 76.42%`, `F1 = 83.56%` (`29 FP`).
   - Tại `50%`: `Recall = 81.37%` (`19 FN`), `Precision = 80.58%`, `F1 = 80.98%` (`20 FP`).
   - Tại `55%–60%`: `Recall = 80.39%` (`20 FN`), `Precision = 82.00%`, `F1 = 81.19%` (`18 FP`).

### 4.4. Tệp đầu ra từ NB04

- **Bảng kết quả (`data/processed/`):** `test_evaluation_summary.csv`.
- **Biểu đồ (`figures/`):** `04_dt_test_metrics.png`, `04_dt_confusion_matrices.png`, `04_dt_roc_pr_curves.png`, `04_dt_overfitting_check.png`, `04_dt_feature_importance.png`, `04_dt_threshold_tradeoff.png`.

### 4.5. Gợi ý câu hỏi vấn đáp nhanh cho Notebook 04

- *Vì sao nhóm thống nhất chọn Post-pruned (5 nút lá) làm `dt_best.joblib` dù trên CV hai cây tương đương và chênh lệch trên Test nhỏ chưa chắc mang ý nghĩa thống kê?* → Chính vì trên Repeated CV (5×3) hai cây đạt hiệu năng tương đương (`F1`: `85.61%` vs `85.41%`; `Recall`: `86.87%` vs `87.19%`) và tập Test chỉ có 184 mẫu (chênh 9 ca có thể do dao động mẫu), nên tiêu chí quyết định hợp lý nhất là độ gọn và khả năng giải thích — cây 5 nút lá chỉ giữ 3 quy luật mạnh nhất, ít nhánh phụ nhạy nhiễu và dễ trình bày nhất cho bác sĩ.
- *Tại sao khi thay đổi ngưỡng từ 0.20 đến 0.40 ở cây Pre-pruned, các chỉ số Precision/Recall lại giữ nguyên một đoạn phẳng?* → Vì một cây quyết định có 15 nút lá chỉ tạo ra tối đa 15 giá trị xác suất rời rạc; mọi ngưỡng nằm giữa hai mức xác suất lá liền kề đều cho cùng tập dự đoán.
- *Hạn chế lớn nhất của việc chỉ dùng 1 cây quyết định là gì và khắc phục thế nào?* → Cây đơn lẻ cắt không gian theo đường vuông góc trục tọa độ, nhạy cảm với tập mẫu nhỏ và xác suất bị rời rạc; hướng phát triển tự nhiên là dùng phương pháp tổ hợp nhiều cây như **Random Forest** hoặc **XGBoost**.
