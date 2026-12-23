# MÔ TẢ DỰ ÁN — LAB 2: KIỂM ĐỊNH ADF & CHUẨN BỊ MÔ HÌNH ARIMA / SARIMA

## 1. Tên dự án
Kiểm định tính dừng (ADF), xác định tham số `(p, d, q)` / `(P, D, Q, s)`, huấn luyện và đánh giá mô hình dự báo ARIMA / SARIMA trên 2 bộ dữ liệu chuỗi thời gian theo tháng (`a10.csv` và `airline-passengers.csv`).

## 2. Bài toán đặt ra
Trước khi dự báo chuỗi thời gian bằng họ mô hình ARIMA / SARIMA, cần kiểm tra tính dừng (stationarity) bằng kiểm định ADF, thực hiện sai phân để xác định bậc `d` (và `D` theo mùa vụ), đọc ACF/PACF của chuỗi đã dừng để đề xuất `(p, d, q)` / `(P, D, Q, s)`, sau đó chia tập train/test theo đúng thứ tự thời gian, chẩn đoán phần dư và đánh giá độ chính xác dự báo.

## 3. Bộ dữ liệu sử dụng
- **Dataset 1 — `data/raw/a10.csv` (chỉ đọc, dùng cho Bài 1–5):**
  - *Mô tả:* Doanh số bán lẻ theo tháng (*Monthly Retail Sales*).
  - *Quy mô:* 204 quan sát theo tháng từ `1991-07-01` đến `2008-06-01`, gồm 2 cột `date` và `value`, không có giá trị thiếu (`0` missing).
- **Dataset 2 — `data/raw/airline-passengers.csv` (chỉ đọc, dùng cho Bài nâng cao SARIMA):**
  - *Mô tả:* Số hành khách hàng không quốc tế theo tháng (*AirPassengers*, chu kỳ mùa vụ `s = 12`).
  - *Quy mô:* 144 quan sát theo tháng từ `1949-01` đến `1960-12`, gồm 2 cột `Month` và `Passengers` *(lưu ý không có dấu `#`)*, không có giá trị thiếu (`0` missing).

## 4. Đầu vào và đầu ra của hệ thống
- **Đầu vào:** Hai tệp CSV gốc tại `data/raw/a10.csv` và `data/raw/airline-passengers.csv`.
- **Đầu ra:** Các biểu đồ PNG trực quan (`docs/images/01..08_*.png`), nhật ký chạy toàn trình (`logs/lab2_run.log`) và báo cáo HTML tự chứa nhúng ảnh Base64 (`docs/report/bao_cao_lab2.html`).

## 5. Đối tượng sử dụng
- **Trong môn học:** Giảng viên và sinh viên môn Phân tích dữ liệu chuỗi thời gian và Dự báo (thực hành Lab 2 và làm chuẩn phối hợp trong nhóm).
- **Hướng ứng dụng:** Quy trình chuẩn kiểm định tính dừng, chọn tham số và kiểm tra chẩn đoán trước khi triển khai mô hình dự báo ARIMA / SARIMA.

## 6. Phạm vi thực hiện và tiêu chí đánh giá
- **Phạm vi thực hiện:** Hoàn thành đủ 5 bài thực hành cơ bản trên `a10.csv` (EDA, ADF gốc, sai phân bậc 1 & ADF lần 2, ACF/PACF chuỗi dừng, ARIMA + chẩn đoán phần dư + dự báo & đánh giá), 1 bài nâng cao SARIMA (7 bước trên `airline-passengers.csv`, so sánh với ARIMA) và 1 báo cáo HTML tổng hợp.
- **Tiêu chí đánh giá:** Không shuffle khi chia `train (80%) / test (20%)`; ghi rõ ADF statistic, `p-value`, `AIC`, `BIC`, `MAE`, `RMSE`, `MAPE`; trả lời đầy đủ các câu hỏi trong đề bài bằng số liệu chạy thực tế từ code.
