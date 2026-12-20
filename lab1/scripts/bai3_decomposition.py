"""
Bài tập 3 (Chương 2): Phân rã chuỗi thời gian (Time-Series Decomposition)
Dữ liệu: AirPassengers.csv (144 tháng, 1949-01 đến 1960-12)
Phương pháp: Classical Multiplicative Decomposition (Y_t = T_t * S_t * R_t)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Lưu ảnh trực tiếp, không mở cửa sổ đồ họa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

# Đường dẫn thư mục (tính từ vị trí file hiện tại)
LAB_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = LAB_DIR / "data" / "raw" / "AirPassengers.csv"
IMAGES_DIR = LAB_DIR / "docs" / "images"

# Cấu hình font hiển thị tiếng Việt
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def run(data_path=DATA_PATH, images_dir=IMAGES_DIR, lags=36):
    # =====================================================
    # BƯỚC 1: Đọc dữ liệu theo tháng
    # =====================================================
    df = pd.read_csv(data_path)
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.sort_values("Month")
    df = df.set_index("Month")

    ts = df["#Passengers"].astype(float)
    ts.index.freq = "MS"  # Tần suất đầu mỗi tháng (Month Start)

    # =====================================================
    # BƯỚC 2: Phân rã Classical Multiplicative (period=12)
    # =====================================================
    # Chọn mô hình nhân vì biên độ mùa vụ tăng dần theo thời gian
    result = seasonal_decompose(ts, model="multiplicative", period=12)

    # =====================================================
    # BƯỚC 3: Vẽ 4 thành phần Observed, Trend, Seasonal, Residual
    # =====================================================
    images_dir.mkdir(parents=True, exist_ok=True)
    decomp_path = images_dir / "04_decomposition.png"

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        "Phân rã chuỗi AirPassengers (Classical Multiplicative, period=12)",
        fontsize=14,
        fontweight="bold",
    )

    # 1. Observed (dữ liệu gốc)
    axes[0].plot(result.observed, color="#1f4e79", linewidth=1.6)
    axes[0].set_title("Observed (Chuỗi gốc)", loc="left", fontweight="bold")
    axes[0].set_ylabel("Hành khách")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # 2. Trend (xu hướng)
    axes[1].plot(result.trend, color="#d95f02", linewidth=1.6)
    axes[1].set_title("Trend (Xu hướng)", loc="left", fontweight="bold")
    axes[1].set_ylabel("Hành khách")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # 3. Seasonal (mùa vụ)
    axes[2].plot(result.seasonal, color="#1b9e77", linewidth=1.6)
    axes[2].axhline(1.0, color="red", linestyle=":", label="Mức nền = 1.0")
    axes[2].set_title("Seasonal (Mùa vụ)", loc="left", fontweight="bold")
    axes[2].set_ylabel("Chỉ số mùa vụ")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    # 4. Residual (phần dư)
    axes[3].plot(result.resid, color="#7570b3", linewidth=1.6)
    axes[3].axhline(1.0, color="red", linestyle=":", label="Mức nền = 1.0")
    axes[3].set_title("Residual (Phần dư)", loc="left", fontweight="bold")
    axes[3].set_ylabel("Hệ số phần dư")
    axes[3].set_xlabel("Thời gian (Năm)")
    axes[3].legend(loc="upper right")
    axes[3].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(decomp_path, dpi=150)
    plt.close(fig)

    # =====================================================
    # BƯỚC 4: Vẽ biểu đồ ACF của phần dư (Residual)
    # =====================================================
    resid = result.resid.dropna()  # Bỏ 12 giá trị NaN ở đầu và cuối
    resid_acf_path = images_dir / "05_residual_acf.png"

    fig, ax = plt.subplots(figsize=(11, 5))
    # bartlett_confint=False để vẽ dải tin cậy 95% cố định (±1.96/sqrt(n)) kiểm tra White Noise
    plot_acf(resid, lags=lags, alpha=0.05, bartlett_confint=False, zero=False, ax=ax)
    ax.set_title(
        f"Biểu đồ ACF của phần dư (Residual) - {lags} lags (CI 95%)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Độ trễ (Lag - tháng)")
    ax.set_ylabel("Hệ số tự tương quan (ACF)")
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(resid_acf_path, dpi=150)
    plt.close(fig)

    # =====================================================
    # BƯỚC 5: Tính số liệu và in nhận xét
    # =====================================================
    # --- Phân tích Xu hướng (Trend) ---
    trend = result.trend.dropna()
    trend_start = trend.iloc[0]
    trend_end = trend.iloc[-1]
    trend_change = trend_end - trend_start
    trend_pct = (trend_end / trend_start - 1) * 100

    # --- Phân tích Mùa vụ (Seasonal) ---
    seasonal_by_month = result.seasonal.groupby(result.seasonal.index.month).mean()
    peak_month = int(seasonal_by_month.idxmax())
    peak_val = float(seasonal_by_month.max())
    trough_month = int(seasonal_by_month.idxmin())
    trough_val = float(seasonal_by_month.min())
    seasonal_range_pct = (peak_val - trough_val) * 100

    # Biên độ dao động tuyệt đối (max - min) năm đầu và năm cuối
    amp_1949 = ts[ts.index.year == 1949].max() - ts[ts.index.year == 1949].min()
    amp_1960 = ts[ts.index.year == 1960].max() - ts[ts.index.year == 1960].min()

    # --- Phân tích Phần dư (Residual) ---
    n_resid = len(resid)
    ci_95 = 1.96 / np.sqrt(n_resid)  # Ngưỡng tin cậy 95% của White Noise
    acf_values = acf(resid, nlags=lags, fft=False)[1:]  # Bỏ lag 0

    sig_lags = []
    for i, val in enumerate(acf_values):
        lag = i + 1
        if abs(val) > ci_95:
            sig_lags.append((lag, round(float(val), 4)))

    # Kiểm định Ljung-Box: nếu p-value > 0.05 thì phần dư không còn tự tương quan (giống White Noise)
    lb = acorr_ljungbox(resid, lags=[12, 24], return_df=True)
    p_lag12 = float(lb.loc[12, "lb_pvalue"])
    p_lag24 = float(lb.loc[24, "lb_pvalue"])

    # In kết quả
    print("=" * 65)
    print("BÀI TẬP 3: PHÂN RÃ CHUỖI THỜI GIAN (CLASSICAL MULTIPLICATIVE)")
    print("=" * 65)
    print(f"Dữ liệu: {len(ts)} tháng (1949-01 đến 1960-12)")
    print()

    print("1. Xu hướng (Trend):")
    print(f"   - Trend tăng từ {trend_start:.2f} (1949-07) lên {trend_end:.2f} (1960-06)")
    print(f"   - Tổng mức tăng: +{trend_change:.2f} (+{trend_pct:.2f}%)")
    print("   => Xu hướng TĂNG rõ rệt và liên tục.")
    print()

    print("2. Mùa vụ (Seasonal):")
    print(f"   - Cao nhất: Tháng {peak_month} (chỉ số = {peak_val:.4f}, cao hơn nền {(peak_val-1)*100:+.2f}%)")
    print(f"   - Thấp nhất: Tháng {trough_month} (chỉ số = {trough_val:.4f}, thấp hơn nền {(trough_val-1)*100:+.2f}%)")
    print(f"   - Biên độ mùa vụ: {seasonal_range_pct:.2f}%")
    print(f"   - Biên độ năm 1949 = {amp_1949:.0f}, năm 1960 = {amp_1960:.0f} (tăng dần -> hợp mô hình nhân)")
    print("   => Mùa vụ MẠNH và lặp lại đều theo chu kỳ 12 tháng.")
    print()

    print("3. Phần dư (Residual) có giống White Noise không?")
    print(f"   - Số điểm hợp lệ: n = {n_resid} (mất 12 điểm NaN ở 2 biên)")
    print(f"   - Mean = {resid.mean():.4f} (kỳ vọng ~ 1.0), Std = {resid.std():.4f}")
    print(f"   - Ngưỡng tin cậy 95% của ACF: ±{ci_95:.4f}")
    print(f"   - Số lag vượt ngưỡng: {len(sig_lags)}/{lags} lag ({len(sig_lags)/lags*100:.2f}%)")
    print(f"   - Các lag vượt ngưỡng: {sig_lags}")
    print(f"   - Ljung-Box p-value: lag 12 = {p_lag12:.2e}, lag 24 = {p_lag24:.2e}")
    if len(sig_lags) == 0 and p_lag12 > 0.05 and p_lag24 > 0.05:
        print("   => Residual giống White Noise.")
    else:
        print("   => Residual CHƯA giống White Noise (vẫn còn tự tương quan ngắn hạn và mùa vụ).")
    print()

    print(f"Đã lưu: {decomp_path}")
    print(f"Đã lưu: {resid_acf_path}")
    print("=" * 65)

    return {
        "trend_start": round(float(trend_start), 2),
        "trend_end": round(float(trend_end), 2),
        "trend_pct": round(float(trend_pct), 2),
        "peak_month": peak_month,
        "peak_val": round(peak_val, 4),
        "trough_month": trough_month,
        "trough_val": round(trough_val, 4),
        "seasonal_range_pct": round(seasonal_range_pct, 2),
        "resid_mean": round(float(resid.mean()), 4),
        "resid_std": round(float(resid.std()), 4),
        "ci_95": round(float(ci_95), 4),
        "n_sig_lags": len(sig_lags),
        "sig_lags": sig_lags,
        "lb_p12": p_lag12,
        "lb_p24": p_lag24,
        "images": [str(decomp_path), str(resid_acf_path)],
    }


if __name__ == "__main__":
    run()
