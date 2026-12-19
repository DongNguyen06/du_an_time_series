# THIẾT KẾ GIẢI PHÁP — LAB 1 (CHƯƠNG 2)
---

## 1. WHAT — Cần làm những việc gì?

1. **Khảo sát & phân tích tự tương quan (Bài 1):** Đọc `AirPassengers.csv`, xem `head`, `info`, vẽ chuỗi gốc và biểu đồ ACF/PACF đến `40` lags.
2. **Kiểm tra White Noise (Bài 2):** Sinh 1.000 điểm nhiễu trắng bằng NumPy, vẽ ACF (ngưỡng tin cậy 95%) và đặt cạnh ACF của `AirPassengers` để đối chiếu.
3. **Phân rã chuỗi thời gian (Bài 3):** Tách chuỗi thành 4 thành phần (Observed, Trend, Seasonal, Residual) bằng Classical Multiplicative (`period=12`) và kiểm tra ACF của Residual.
4. **Kiểm tra & xử lý chất lượng dữ liệu (Bài 4):** Trên bản sao dữ liệu, giả lập `NaN` → kiểm tra `isna().sum()` → so sánh `ffill` và `interpolation`; kiểm tra ngoại lai trên dữ liệu gốc (Rolling mean/std, Z-score, IQR) kèm 1–2 spike giả lập để minh họa xử lý trước/sau.
5. **Trực quan hóa & xuất báo cáo HTML (Bài 5 & 6):** Vẽ Line chart, Rolling mean/std (`window=12`), Seasonal plot theo tháng, Heatmap (`month × year`), rồi ghép số liệu thật + ảnh Base64 thành `bao_cao_lab1.html` đủ 7 mục.

---

## 2. WHY — Tại sao chọn thiết kế này?

- **Dùng `AirPassengers` cho cả 6 bài:** Chuỗi theo tháng (144 quan sát) đáp ứng đồng thời Bài 2 (so sánh trực tiếp `AirPassengers`), Bài 3 (chu kỳ tháng) và Bài 5 (`window=12`, heatmap `month × year`).
- **Chọn Classical Multiplicative (`period=12`):** Biên độ dao động mùa vụ của chuỗi tăng dần theo thời gian nên phù hợp mô hình nhân ($Y_t = T_t \times S_t \times R_t$); giữ nguyên đơn vị hành khách giúp dễ đọc báo cáo.
- **Vẽ thêm ACF cho Residual ở Bài 3:** Có cơ sở định lượng theo dải tin cậy 95% để kết luận phần dư có giống White Noise hay không.
- **Giả lập `NaN` và spike trên bản sao ở Bài 4:** Dữ liệu gốc rất sạch; thử nghiệm trên bản sao giúp giữ nguyên `data/raw/`, đồng thời có giá trị thật để đo sai số `ffill` so với `interpolation` và vẽ rõ đồ thị trước–sau xử lý ngoại lai.
- **Kết hợp Rolling mean/std với Z-score và IQR:** Chuỗi có xu hướng tăng dài hạn nên Z-score/IQR toàn chuỗi dễ bắt nhầm đỉnh ở các năm cuối; Rolling so với 12 tháng láng giềng phát hiện spike cục bộ chính xác hơn.
- **Thuần Python (`.py`) + `logs/` + HTML nhúng Base64:** Chỉ cần chạy 1 lệnh là cập nhật toàn bộ ảnh, log và báo cáo; file HTML tự chứa mở độc lập trên mọi trình duyệt không bị lỗi đường dẫn ảnh.

---

## 3. WHICH — Công cụ và tiêu chí sử dụng

| Thành phần | Lựa chọn | Vai trò |
| :--- | :--- | :--- |
| **Môi trường Python** | Conda `Mikoto` (Python 3.10.20) | Môi trường chạy thống nhất cho toàn bộ script |
| **Xử lý & tính toán** | `pandas` (2.3.3), `numpy` (1.26.4) | Đọc CSV, xử lý thời gian, sinh White Noise, `ffill`/nội suy, rolling |
| **Thống kê chuỗi thời gian** | `statsmodels` (0.15.0) | `plot_acf`, `plot_pacf`, `seasonal_decompose` |
| **Trực quan hóa** | `matplotlib` (3.10.9), `seaborn` (0.13.2) | Vẽ và lưu 10 biểu đồ PNG (gồm heatmap mùa vụ) |
| **Tiêu chí đối soát** | Dải tin cậy 95% (ACF/PACF); MAE/RMSE (Missing); Rolling / Z-score / IQR (Outliers) | Đánh giá định lượng thay vì chỉ nhận xét cảm tính |

---

## 4. WHEN — Trình tự thực hiện

1. **Bước 1:** Chuẩn bị cây thư mục `du_an_time_series/lab1/` và đặt dữ liệu gốc tại `data/raw/AirPassengers.csv`.
2. **Bước 2:** Viết tài liệu mô tả (`project_description.md`) và thiết kế (`project_design.md`).
3. **Bước 3:** Chia nhóm cài đặt riêng 5 module phân tích & vẽ biểu đồ (`scripts/bai1_acf_pacf.py` → `scripts/bai5_visualization.py`).
4. **Bước 4:** Cài đặt module dựng báo cáo HTML tự chứa 7 mục (`scripts/bai6_report.py`).
5. **Bước 5:** Chạy toàn trình bằng `scripts/run_lab1.py`, kiểm tra log, ảnh, báo cáo HTML và cập nhật số liệu thực tế vào mục 6 bên dưới.

---

## 5. WHERE — Cây thư mục

```text
du_an_time_series/lab1/
├── data/raw/AirPassengers.csv           # Dữ liệu gốc (chỉ đọc)
├── docs/
│   ├── description/
│   │   ├── project_description.md       # Mô tả bài toán & phạm vi
│   │   └── project_design.md            # Thiết kế giải pháp (tệp này)
│   ├── images/                          # 10 biểu đồ PNG (01..10) sinh từ Bài 1–5
│   └── report/bao_cao_lab1.html         # Báo cáo HTML 7 mục tự chứa (Base64)
├── logs/lab1_run.log                    # Nhật ký thực thi & tóm tắt số liệu
└── scripts/
    ├── bai1_acf_pacf.py                 # Bài 1: Tải dữ liệu & ACF/PACF (40 lags)
    ├── bai2_white_noise.py              # Bài 2: White Noise (1.000 điểm) vs AirPassengers
    ├── bai3_decomposition.py            # Bài 3: Phân rã Classical Multiplicative & ACF phần dư
    ├── bai4_data_quality.py             # Bài 4: Missing (ffill vs interpolation) & Outliers
    ├── bai5_visualization.py            # Bài 5: Rolling mean/std, Seasonal plot & Heatmap
    ├── bai6_report.py                   # Bài 6: Dựng báo cáo HTML 7 mục (nhúng Base64)
    └── run_lab1.py                      # Kịch bản tổng hợp chạy lần lượt Bài 1 → Bài 6
```
---

## 6. HOW — Chi tiết triển khai từng bước


1. **Bài 1 (ACF/PACF):** Đọc `data/raw/AirPassengers.csv` (`Month` làm `DatetimeIndex`, cột giá trị `#Passengers`) ➔ kiểm tra `head`/`info`, tính và vẽ ACF/PACF đến `40` lags ➔ xuất `01_raw_series.png`, `02_acf_pacf.png`.
2. **Bài 2 (White Noise):** Sinh `1.000` điểm $N(0, 1)$ với `seed` cố định ➔ vẽ đối chiếu ACF của White Noise và `AirPassengers` (ngưỡng 95%, `lags=40`) ➔ xuất `03_white_noise_vs_ap.png`.
3. **Bài 3 (Phân rã):** Chạy `seasonal_decompose(..., model='multiplicative', period=12)` ➔ vẽ 4 thành phần + vẽ ACF phần dư (bỏ `NaN` ở biên) ➔ xuất `04_decomposition.png`, `05_residual_acf.png`.
4. **Bài 4 (Chất lượng dữ liệu):**
   - *Missing:* Trên bản sao, tạo `NaN` giả lập (gồm thiếu lẻ và thiếu đoạn ngắn) ➔ `isna().sum()` ➔ điền bằng `ffill` và `interpolate(method='time')`, tính MAE/RMSE so với giá trị gốc ➔ xuất `06_missing_handling.png`.
   - *Outliers:* Kiểm tra dữ liệu gốc bằng Rolling mean/std (`window=12`), Z-score, IQR; đồng thời chèn 1–2 điểm spike giả lập trên bản sao, phát hiện bằng Rolling và xử lý bằng nội suy/trung vị cửa sổ ➔ xuất `07_outliers_before_after.png`.
5. **Bài 5 (Trực quan hóa):** Vẽ chuỗi gốc kèm Rolling mean & Rolling std (`window=12`), Seasonal plot theo tháng (1–12), và Heatmap (`month × year`) ➔ xuất `08_rolling_mean_std.png`, `09_seasonal_plot.png`, `10_heatmap_seasonality.png`.
6. **Bài 6 (Báo cáo HTML):** `bai6_report.py` mã hóa Base64 toàn bộ 10 ảnh PNG và kết xuất đủ 7 mục báo cáo vào `docs/report/bao_cao_lab1.html`.
