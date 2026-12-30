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
│   ├── images/                        # 8 biểu đồ PNG (01..08) sinh từ Bài 1–6
│   └── report/
│       ├── bao_cao_lab2.html          # Báo cáo HTML 8 mục tự chứa (Base64 + bảng gập từng lag)
│       └── acf_pacf_values.md         # Bảng số liệu chi tiết từng lag (132 dòng) cho toàn bộ hình ACF/PACF
├── logs/lab2_run.log                  # Nhật ký thực thi & tóm tắt số liệu
├── notebooks/lab2_report.ipynb        # Notebook trình bày Bài 1–6 (tái sử dụng scripts/)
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

## 6. HOW — Chi tiết triển khai từng bước (kèm số liệu thực đo)

1. **Bài 1 (`bai1_eda.py`):** Đọc `data/raw/a10.csv` (`204` tháng, `1991-07-01 → 2008-06-01`, `0` thiếu, `min = 2.8145`, `max = 29.6654`, TB năm `1992 = 3.81 → 2007 = 22.14` gấp `5.82×`, đỉnh `T1`, đáy `T2`, mùa vụ nhân) ➔ xuất `docs/images/01_a10_raw_series.png`.
2. **Bài 2 (`bai2_adf.py`):** Kiểm định ADF chuỗi gốc `a10.csv` ➔ `ADF = 3.1452`, `p = 1.0`, `Critical Values` (`1% = -3.4656`, `5% = -2.8770`, `10% = -2.5750`) ➔ kết luận **không dừng**.
3. **Bài 3 (`bai3_diff_adf.py`):** Sai phân bậc 1 `y.diff(1)` chưa dừng ở 5% (`ADF = -2.4952`, `p = 0.1167`) do biên độ phình to; sau biến đổi `log(y).diff(1)` chuỗi đạt tính dừng rõ rệt (`ADF = -4.5194`, `p = 0.0001813`) ➔ chốt `d = 1` trên `log(y)` ➔ xuất `docs/images/02_a10_diff1.png`.
4. **Bài 4 (`bai4_acf_pacf.py`):** Vẽ ACF & PACF của `log(a10).diff(1)` (`n = 203`, ngưỡng 95% cố định `±0.1376`) ➔ `9/36` lag ACF và `10/36` lag PACF vượt ngưỡng (vùng lag ngắn cắt cụt sau `lag 1 = -0.3075`, đỉnh mùa vụ mạnh tại `lag 12 = +0.8203`, `24`, `36`) ➔ đề xuất `ARIMA(1,1,1)` và `ARIMA(2,1,1)` ➔ xuất `docs/images/03_a10_acf_pacf_diff1.png`.
5. **Bài 5 (`bai5_arima.py`):** Chia `train 80% (163 tháng) / test 20% (41 tháng)` không shuffle trên `log(y)` ➔ chọn `ARIMA(1,1,1)` (`AIC = -131.05`, `BIC = -121.79`, tốt hơn `ARIMA(2,1,1)` `AIC = -129.53`), quy đổi `exp()` về thang gốc đạt `MAE = 3.83`, `RMSE = 4.87`, `MAPE = 18.49%`; phần dư còn tự tương quan mùa vụ mạnh (`3/36` lag vượt tại `12, 24, 36`, Ljung-Box `p(12) = 3.29e-24`) ➔ xuất `04_a10_arima_residuals.png`, `05_a10_arima_forecast.png`.
6. **Bài 6 (`bai6_sarima.py` — Nâng cao):** Trên `airline-passengers.csv` (`144` tháng, `train 115 / test 29`): ADF gốc `p = 0.9919` ➔ `d = 1` `p = 0.0542` ➔ `d = 1, D = 1, s = 12` `ADF = -15.5956`, `p = 1.86e-28` (dừng mạnh); chọn `SARIMA(1,1,0)(1,1,0,12)` (`AIC = 755.75`, `BIC = 763.63`, phần dư đạt White Noise `Ljung-Box p(12) = 0.5556`) đạt `MAE = 23.69`, `RMSE = 30.22`, `MAPE = 5.08%`, vượt trội `ARIMA(1,1,1)` (`MAE = 85.25`, `RMSE = 97.50`, `MAPE = 21.29%` — giảm `72.21%` MAE, `69.01%` RMSE) ➔ xuất `06_ap_raw_and_diff.png`, `07_ap_acf_pacf_diff.png`, `08_ap_sarima_vs_arima.png`.
7. **Bài 7 & Toàn trình (`bai7_report.py`, `run_lab2.py`):** Chạy 1 lệnh `python lab2/scripts/run_lab2.py` (~`4.67` giây) ghi nhật ký tại `logs/lab2_run.log`, xuất báo cáo HTML 8 mục tự chứa `docs/report/bao_cao_lab2.html` (`2,121.3 KB`, nhúng Base64 đủ `8` ảnh + `4` bảng `<details>`) và bảng số liệu chi tiết từng lag `docs/report/acf_pacf_values.md` (`132` dòng lag).
