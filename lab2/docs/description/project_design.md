# THIẾT KẾ GIẢI PHÁP — LAB 2: KIỂM ĐỊNH ADF & MÔ HÌNH ARIMA / SARIMA
---

## 1. WHAT — Cần làm những việc gì?

1. **Bài 1 — Khám phá dữ liệu EDA (`a10.csv`):** Đọc dữ liệu, chuyển `date` làm chỉ số thời gian, vẽ chuỗi gốc và nhận xét xu hướng, mùa vụ, khả năng dừng.
2. **Bài 2 — Kiểm định ADF chuỗi gốc (`a10.csv`):** Chạy kiểm định Augmented Dickey-Fuller (`adfuller`), ghi nhận `ADF statistic`, `p-value`, các ngưỡng tới hạn và trả lời 3 câu hỏi về $H_0$, `p-value`, tính dừng.
3. **Bài 3 — Sai phân bậc 1 & kiểm định ADF lần 2 (`a10.csv`):** Lấy sai phân bậc 1, vẽ chuỗi sau sai phân, chạy ADF lần 2 và chốt tham số `d` trong ARIMA.
4. **Bài 4 — Phân tích ACF & PACF (`a10.csv`):** Vẽ ACF/PACF của chuỗi đã dừng, xác định lag cắt cụt và đề xuất bộ tham số `(p, d, q)`.
5. **Bài 5 — Thiết lập ARIMA, Dự đoán & Đánh giá (`a10.csv`):** Chia `train (80%)` / `test (20%)` giữ đúng thứ tự thời gian; fit 1–2 mô hình ARIMA (vd `ARIMA(1,1,1)`, `ARIMA(2,1,1)`), ghi `AIC`/`BIC`; chẩn đoán phần dư (plot + ACF + kiểm tra `mean ≈ 0` & tự tương quan); dự báo trên tập test, vẽ `Train / Test / Forecast`, tính `MAE`, `RMSE`, `MAPE` và trả lời đủ 9 câu hỏi của đề.
6. **Bài 6 (Nâng cao) — Mô hình SARIMA (`airline-passengers.csv`):** Thực hiện 7 bước: vẽ chuỗi ➔ ADF gốc ➔ sai phân thường (`d = 1`) + mùa vụ (`D = 1, s = 12`) ➔ ACF/PACF chọn `(p, q, P, Q)` ➔ Fit SARIMA ➔ Forecast & đánh giá (`MAE`, `RMSE`, `MAPE`) ➔ so sánh trực tiếp với ARIMA không mùa vụ.
7. **Bài 7 & Pipeline tổng (`bai7_report.py`, `run_lab2.py`):** Chạy nối tiếp Bài 1 → Bài 6, ghi log vào `logs/lab2_run.log`, nhúng toàn bộ ảnh Base64 thành báo cáo HTML tự chứa `docs/report/bao_cao_lab2.html`.

---

## 2. WHY — Tại sao chọn thiết kế này?

- **Tách riêng 1 file `.py` cho mỗi bài (`bai1..bai6` + `bai7_report.py`):** Bám sát 1–1 từng mục trong đề PDF, dễ phân công song song cho các thành viên nộp PR mà không xung đột code.
- **Chia `train (80%) / test (20%)` theo thứ tự thời gian (không shuffle):** Tránh rò rỉ dữ liệu tương lai (*data leakage*) và phản ánh đúng kịch bản dự báo ngoài mẫu.
- **Kết hợp cả `AIC/BIC`, Residual Diagnostics và `MAE/RMSE/MAPE`:** Đảm bảo chọn mô hình vừa khớp tốt trên tập huấn luyện, phần dư đạt gần White Noise, vừa dự báo chính xác trên tập kiểm thử.
- **Dùng `SARIMAX` với `s = 12, d = 1, D = 1` ở Bài 6:** `AirPassengers` có xu hướng tăng và mùa vụ 12 tháng rõ rệt; so sánh trực tiếp SARIMA với ARIMA cho thấy giá trị của thành phần mùa vụ.
- **Thuần Python (`.py`) + `logs/` + HTML nhúng Base64:** Giống chuẩn Lab 1 — chỉ cần 1 lệnh `python lab2/scripts/run_lab2.py` là sinh đồng bộ ảnh, nhật ký kiểm chứng và báo cáo HTML mở độc lập.

---

## 3. WHICH — Công cụ và tiêu chí sử dụng

| Thành phần | Lựa chọn | Vai trò |
| :--- | :--- | :--- |
| **Môi trường Python** | Conda `Mikoto` (Python 3.10.20) | Môi trường chạy thống nhất cho toàn bộ nhóm |
| **Xử lý & tính toán** | `pandas` (2.3.3), `numpy` (1.26.4) | Đọc CSV, lập `DatetimeIndex`, sai phân, chia train/test, tính MAE/RMSE/MAPE |
| **Kiểm định & mô hình** | `statsmodels` (0.15.0) | `adfuller`, `plot_acf`, `plot_pacf`, `acorr_ljungbox`, `ARIMA`, `SARIMAX` |
| **Trực quan hóa** | `matplotlib` (3.10.9), `seaborn` (0.13.2) | Vẽ và lưu các biểu đồ PNG (`01..08`) |
| **Tiêu chí đánh giá** | ADF (`p < 0.05`), `AIC` / `BIC`, Ljung-Box phần dư, `MAE`, `RMSE`, `MAPE` | Đối soát định lượng cho cả ARIMA và SARIMA |

---

## 4. WHEN — Trình tự thực hiện

1. **Bước 1:** Tải 2 bộ dữ liệu gốc vào `lab2/data/raw/` (`a10.csv`, `airline-passengers.csv`).
2. **Bước 2:** Hoàn thiện tài liệu mô tả, thiết kế và dựng sườn thư mục cùng 8 tệp `scripts/*.py` rỗng.
3. **Bước 3:** Chia nhóm cài đặt độc lập các module `bai1_eda.py` → `bai6_sarima.py` (mỗi module có hàm `run(...) -> dict` và chạy lẻ được qua `if __name__ == "__main__":`).
4. **Bước 4:** Tổng hợp báo cáo HTML (`bai7_report.py`) và kịch bản chạy toàn trình (`run_lab2.py`).
5. **Bước 5:** Chạy `python lab2/scripts/run_lab2.py`, kiểm tra log, biểu đồ, báo cáo HTML và điền số liệu thực đo vào mục 6 bên dưới.

---

## 5. WHERE — Cây thư mục

```text
du_an_time_series/lab2/
├── data/raw/
│   ├── a10.csv                        # Dataset 1: Monthly Retail Sales (204 tháng, 1991-07 → 2008-06)
│   └── airline-passengers.csv         # Dataset 2: AirPassengers (144 tháng, 1949-01 → 1960-12)
├── docs/
│   ├── description/
│   │   ├── project_description.md     # Mô tả bài toán & phạm vi
│   │   └── project_design.md          # Thiết kế giải pháp (tệp này)
│   ├── images/                        # Biểu đồ PNG (01..08) sinh từ Bài 1–6
│   └── report/bao_cao_lab2.html       # Báo cáo HTML tự chứa (nhúng Base64)
├── logs/lab2_run.log                  # Nhật ký thực thi & tóm tắt số liệu
└── scripts/
    ├── bai1_eda.py                    # Bài 1: EDA chuỗi a10.csv
    ├── bai2_adf.py                    # Bài 2: Kiểm định ADF trên chuỗi gốc a10.csv
    ├── bai3_diff_adf.py               # Bài 3: Sai phân bậc 1 & ADF lần 2 (chốt d)
    ├── bai4_acf_pacf.py               # Bài 4: ACF & PACF chuỗi đã dừng (đề xuất p, d, q)
    ├── bai5_arima.py                  # Bài 5: ARIMA (train/test 80-20, AIC/BIC, Residual, Forecast, MAE/RMSE/MAPE)
    ├── bai6_sarima.py                 # Bài nâng cao: SARIMA 7 bước trên airline-passengers.csv & so sánh ARIMA
    ├── bai7_report.py                 # Tổng hợp báo cáo HTML tự chứa (nhúng Base64)
    └── run_lab2.py                    # Kịch bản tổng hợp chạy lần lượt Bài 1 → Bài 7
```

---

## 6. HOW — Quy ước triển khai từng module *(số liệu thực đo sẽ cập nhật sau khi chạy `run_lab2.py`)*

1. **Bài 1 (`bai1_eda.py`):** Đọc `data/raw/a10.csv` (cột `date`, `value`), đặt `date` làm `DatetimeIndex`, vẽ `docs/images/01_a10_raw_series.png` và trả lời 3 câu hỏi (xu hướng, mùa vụ, khả năng dừng).
2. **Bài 2 (`bai2_adf.py`):** Chạy `adfuller` trên chuỗi gốc `a10.csv`, in & trả về `ADF statistic`, `p-value`, ngưỡng tới hạn `1%/5%/10%`, kết luận Dừng/Không dừng và trả lời 3 câu hỏi về $H_0$, `p-value`.
3. **Bài 3 (`bai3_diff_adf.py`):** Tính sai phân bậc 1 (`diff(1).dropna()`), vẽ `docs/images/02_a10_diff1.png`, chạy `adfuller` lần 2 và chốt giá trị `d`.
4. **Bài 4 (`bai4_acf_pacf.py`):** Vẽ ACF & PACF của chuỗi đã dừng vào `docs/images/03_a10_acf_pacf_diff1.png`, xác định lag cắt cụt và đề xuất 1–2 bộ `(p, d, q)`.
5. **Bài 5 (`bai5_arima.py`):** Chia `train 80% / test 20%` (không shuffle) ➔ fit 1–2 mô hình ARIMA (ghi `AIC`, `BIC`, trạng thái hội tụ) ➔ vẽ chẩn đoán phần dư `docs/images/04_a10_arima_residuals.png` (residual theo thời gian + ACF + Ljung-Box) ➔ dự báo trên tập test, vẽ `docs/images/05_a10_arima_forecast.png` (`Train / Test / Forecast`), tính `MAE`, `RMSE`, `MAPE` và trả lời đủ 9 câu hỏi của đề.
6. **Bài 6 (`bai6_sarima.py` — Nâng cao):** Đọc `data/raw/airline-passengers.csv` (cột `Month`, `Passengers`) ➔ vẽ chuỗi gốc & sau sai phân thường + mùa vụ (`d=1, D=1, s=12`) vào `docs/images/06_ap_raw_and_diff.png` ➔ chạy ADF gốc & sau sai phân ➔ vẽ ACF/PACF vào `docs/images/07_ap_acf_pacf_diff.png` chọn `(p, q, P, Q)` ➔ chia `80/20`, fit `SARIMAX` và 1 mô hình `ARIMA` đối chiếu ➔ vẽ so sánh dự báo `docs/images/08_ap_sarima_vs_arima.png` kèm bảng `MAE`, `RMSE`, `MAPE`.
7. **Bài 7 & Toàn trình (`bai7_report.py`, `run_lab2.py`):** Gọi nối tiếp `bai1..bai6`, ghi toàn bộ kết quả vào `logs/lab2_run.log`, nhúng Base64 đủ `01..08` ảnh PNG vào `docs/report/bao_cao_lab2.html`.
