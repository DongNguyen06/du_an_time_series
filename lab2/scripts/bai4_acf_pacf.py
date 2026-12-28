"""
Bài tập 4 (Lab 2 - Chương 3): Phân tích ACF & PACF của chuỗi đã dừng
Nối tiếp kết quả Bài 3 (bai3_diff_adf.py):
  - Sai phân bậc 1 trên y gốc chưa dừng (p = 0.1167)
  - Log rồi sai phân bậc 1: log(y).diff(1) đã đạt tính dừng (p = 0.0001813) -> chọn d = 1
Dữ liệu: a10.csv (204 tháng, 1991-07 đến 2008-06)
Đầu ra:  lab2/docs/images/03_a10_acf_pacf_diff1.png
"""

import os

import matplotlib
matplotlib.use("Agg")  # Lưu ảnh trực tiếp, không mở cửa sổ đồ họa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, adfuller, pacf

# Đường dẫn file dữ liệu và nơi lưu ảnh
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "a10.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "docs", "images")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def run(data_path=DATA_PATH, images_dir=IMAGES_DIR, lags=36):
    # BƯỚC 1: Đọc dữ liệu và đặt cột date làm chỉ số thời gian
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df = df.set_index("date")
    y = df["value"]

    # BƯỚC 2: Dùng chuỗi đã dừng theo kết luận Bài 3: log(y) sai phân bậc 1 (d = 1)
    y_log = np.log(y)
    y_stationary = y_log.diff(1).dropna()

    adf_res = adfuller(y_stationary)
    adf_stat = adf_res[0]
    adf_p = adf_res[1]

    # BƯỚC 3: Vẽ biểu đồ ACF và PACF của chuỗi đã dừng log(y).diff(1)
    os.makedirs(images_dir, exist_ok=True)
    output_path = os.path.join(images_dir, "03_a10_acf_pacf_diff1.png")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # ACF giúp gợi ý bậc q (MA)
    plot_acf(y_stationary, lags=lags, alpha=0.05, bartlett_confint=False, zero=False, ax=axes[0], title="")
    axes[0].set_title("ACF — Chuỗi log(a10) sau sai phân bậc 1 (gợi ý bậc q)", fontweight="bold")
    axes[0].set_xlabel("Độ trễ (Lag - tháng)")
    axes[0].set_ylabel("ACF")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # PACF giúp gợi ý bậc p (AR)
    plot_pacf(y_stationary, lags=lags, alpha=0.05, zero=False, ax=axes[1], title="")
    axes[1].set_title("PACF — Chuỗi log(a10) sau sai phân bậc 1 (gợi ý bậc p)", fontweight="bold")
    axes[1].set_xlabel("Độ trễ (Lag - tháng)")
    axes[1].set_ylabel("PACF")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    # BƯỚC 4: Tính giá trị ACF/PACF và liệt kê các lag vượt ngưỡng 95%
    n = len(y_stationary)
    ci_95 = 1.96 / np.sqrt(n)  # Dải tin cậy 95%

    acf_vals = acf(y_stationary, nlags=lags)
    pacf_vals = pacf(y_stationary, nlags=lags, method="ywm")  # Cùng công thức với plot_pacf

    sig_acf = []
    sig_pacf = []
    for lag in range(1, lags + 1):
        if abs(acf_vals[lag]) > ci_95:
            sig_acf.append((lag, round(float(acf_vals[lag]), 4)))
        if abs(pacf_vals[lag]) > ci_95:
            sig_pacf.append((lag, round(float(pacf_vals[lag]), 4)))

    # BƯỚC 5: In kết quả và trả lời 3 câu hỏi Bài 4
    print("===== BÀI 4 (LAB 2): PHÂN TÍCH ACF & PACF — log(a10).diff(1) =====")
    print("Số quan sát gốc:", len(y), "| Sau log + sai phân bậc 1:", n)
    print(f"ADF log(y).diff(1): stat = {adf_stat:.4f}, p-value = {adf_p:.6f} (đã dừng, chọn d = 1)")
    print(f"Ngưỡng tin cậy 95%: ±{ci_95:.4f}")
    print()

    print("1. ACF vượt ngưỡng 95%:", sig_acf)
    print(
        f"   -> Vùng lag nhỏ: lag 1 = {acf_vals[1]:+.4f} vượt ngưỡng, sau đó lag 2..10 nằm trong ±{ci_95:.4f}"
    )
    print(
        f"   -> Đỉnh mùa vụ rất mạnh: lag 12 = {acf_vals[12]:+.4f}, "
        f"lag 24 = {acf_vals[24]:+.4f}, lag 36 = {acf_vals[36]:+.4f}."
    )
    print()

    print("2. PACF vượt ngưỡng 95%:", sig_pacf)
    print(
        f"   -> Vùng lag nhỏ: lag 1 = {pacf_vals[1]:+.4f} mạnh nhất, "
        f"lag 2 = {pacf_vals[2]:+.4f}, lag 3 = {pacf_vals[3]:+.4f}."
    )
    print()

    print("3. Gợi ý mô hình (trên chuỗi log(y), với d = 1 theo Bài 3):")
    print("   -> ARIMA(1, 1, 1) và ARIMA(2, 1, 1) (có thể đối chiếu thêm ARIMA(3, 1, 1)).")
    print("   -> Do còn đỉnh mùa vụ rất mạnh (lag 12, 24, 36), nên dùng thêm SARIMA với chu kỳ s = 12.")
    print("Đã lưu biểu đồ:", output_path)

    return {
        "n_stationary": n,
        "adf_stat": float(adf_stat),
        "adf_p": float(adf_p),
        "d": 1,
        "ci_95": float(ci_95),
        "sig_acf": sig_acf,
        "sig_pacf": sig_pacf,
        "suggested_models": ["ARIMA(1,1,1)", "ARIMA(2,1,1)"],
        "image": output_path,
    }


if __name__ == "__main__":
    run()
