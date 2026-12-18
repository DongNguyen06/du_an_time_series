# MÔ TẢ DỰ ÁN — LAB 1: KHÁM PHÁ ĐẶC TÍNH DỮ LIỆU CHUỖI THỜI GIAN (CHƯƠNG 2)

## 1. Tên dự án
Khám phá đặc tính dữ liệu chuỗi thời gian và đánh giá khả năng dự báo trên bộ dữ liệu `AirPassengers`.

## 2. Bài toán đặt ra
Trước khi xây dựng mô hình dự báo lượng hành khách hàng không theo tháng, cần kiểm tra xem chuỗi dữ liệu có quy luật (tự tương quan, xu hướng, mùa vụ) hay chỉ là nhiễu trắng ngẫu nhiên, đồng thời kiểm tra chất lượng dữ liệu (dữ liệu thiếu, ngoại lai) để kết luận dữ liệu có phù hợp cho bài toán dự báo hay không.

## 3. Bộ dữ liệu sử dụng
- **Nguồn tệp:** `data/raw/AirPassengers.csv` (chỉ đọc, không sửa đè).
- **Quy mô:** 144 quan sát theo tháng từ `1949-01` đến `1960-12`, gồm 2 cột: `Month` (tháng) và `#Passengers` (số lượng hành khách, đơn vị nghìn người).
- **Dữ liệu thực nghiệm bổ sung:** Chuỗi White Noise 1.000 điểm sinh bằng NumPy (Bài 2) và bản sao giả lập thiếu dữ liệu (`NaN`) / điểm ngoại lai (Bài 4).

## 4. Đầu vào và đầu ra của hệ thống
- **Đầu vào:** Tệp `data/raw/AirPassengers.csv`.
- **Đầu ra:** 10 biểu đồ trực quan (`docs/images/*.png`), nhật ký chạy chương trình (`logs/lab1_run.log`) và báo cáo tổng hợp HTML tự chứa đủ 7 mục (`docs/report/bao_cao_lab1.html`).

## 5. Đối tượng sử dụng
- **Trong môn học:** Giảng viên và sinh viên môn Phân tích dữ liệu chuỗi thời gian và Dự báo (thực hành Chương 2 và làm tài liệu thống nhất trong nhóm).
- **Hướng ứng dụng:** Quy trình kiểm tra đầu vào chuẩn trước khi huấn luyện mô hình dự báo chuỗi thời gian.

## 6. Phạm vi thực hiện và tiêu chí đánh giá
- **Phạm vi thực hiện:** Hoàn thành đủ 6 bài tập Chương 2 — phân tích ACF/PACF (40 lags), kiểm tra White Noise, phân rã chuỗi (Classical Multiplicative), kiểm tra & xử lý chất lượng dữ liệu (Missing, Outliers), trực quan hóa chuyên sâu và viết báo cáo HTML 7 mục.
- **Tiêu chí đánh giá:** Đủ 6 bài tập và 7 mục báo cáo; biểu đồ rõ ràng; các nhận xét dựa trên số liệu thực tế chạy từ code (ngưỡng tin cậy 95% của ACF/PACF, sai số giữa `ffill` và `interpolation`, kết quả phát hiện ngoại lai, kiểm tra phần dư).
