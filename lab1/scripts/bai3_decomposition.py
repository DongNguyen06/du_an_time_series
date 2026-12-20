"""Bài tập 3 (Chương 2): Phân rã chuỗi thời gian (Time-Series Decomposition).

Phân rã chuỗi dữ liệu theo tháng `AirPassengers` bằng phương pháp
Classical Multiplicative Decomposition (Y_t = T_t * S_t * R_t, period=12),
vẽ 4 thành phần (Observed, Trend, Seasonal, Residual) và biểu đồ ACF
của phần dư (Residual) kèm dải tin cậy 95% và kiểm định Ljung-Box.

Đầu ra:
    - docs/images/04_decomposition.png
    - docs/images/05_residual_acf.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

# Đường dẫn mặc định tính theo vị trí tệp script
LAB_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = LAB_DIR / "data" / "raw" / "AirPassengers.csv"
DEFAULT_IMAGES_DIR = LAB_DIR / "docs" / "images"

# Cấu hình font & giao diện biểu đồ
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_air_passengers(data_path: Path = DEFAULT_DATA_PATH) -> pd.Series:
    """Đọc tệp AirPassengers.csv thành chuỗi thời gian có DatetimeIndex."""
    df = pd.read_csv(data_path)
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.sort_values("Month").set_index("Month")
    series = df["#Passengers"].astype(float)
    series.index.freq = "MS"
    series.name = "#Passengers"
    return series


def plot_decomposition(result: Any, output_path: Path) -> None:
    """Vẽ và lưu 4 thành phần: Observed, Trend, Seasonal, Residual."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        "Phân rã chuỗi thời gian AirPassengers (Classical Multiplicative, period=12)\n"
        r"$Y_t = T_t \times S_t \times R_t$",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    components = [
        ("Observed (Chuỗi gốc)", result.observed, "#1f4e79", "Hành khách (nghìn người)"),
        ("Trend (Xu hướng)", result.trend, "#d95f02", "Hành khách (nghìn người)"),
        ("Seasonal (Mùa vụ)", result.seasonal, "#1b9e77", "Chỉ số mùa vụ"),
        ("Residual (Phần dư)", result.resid, "#7570b3", "Hệ số phần dư"),
    ]

    for ax, (title, data, color, ylabel) in zip(axes, components):
        ax.plot(data.index, data.values, color=color, linewidth=1.6)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

        if title.startswith("Seasonal") or title.startswith("Residual"):
            ax.axhline(1.0, color="#c0392b", linestyle=":", linewidth=1.2, alpha=0.85, label="Mức cơ sở = 1.0")
            ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Thời gian (Năm)", fontsize=10)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_residual_acf(resid: pd.Series, output_path: Path, lags: int = 36) -> None:
    """Vẽ và lưu biểu đồ ACF của phần dư (Residual) với dải tin cậy 95%."""
    fig, ax = plt.subplots(figsize=(11, 5))
    plot_acf(
        resid,
        lags=lags,
        alpha=0.05,
        bartlett_confint=False,
        ax=ax,
        zero=False,
        color="#1f4e79",
        vlines_kwargs={"colors": "#1f4e79", "linewidth": 1.4},
    )
    ax.set_title(
        f"Biểu đồ ACF của phần dư (Residual) — Classical Multiplicative ({lags} lags, CI 95%)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Độ trễ (Lag - tháng)", fontsize=10)
    ax.set_ylabel("Hệ số tự tương quan (ACF)", fontsize=10)
    ax.set_xticks(range(0, lags + 1, 3))
    ax.grid(True, linestyle="--", alpha=0.4)

    n = len(resid)
    ci = 1.96 / np.sqrt(n)
    ax.text(
        0.99,
        0.94,
        f"Số quan sát hợp lệ: n = {n}\nNgưỡng tin cậy 95%: ±{ci:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cbd5e1"},
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def analyze_decomposition(series: pd.Series, result: Any, lags: int = 36) -> dict[str, Any]:
    """Tính các chỉ số định lượng cho Trend, Seasonal và Residual."""
    # 1. Phân tích Trend (bỏ NaN ở biên do trượt cửa sổ 12 tháng)
    trend = result.trend.dropna()
    trend_start = float(trend.iloc[0])
    trend_end = float(trend.iloc[-1])
    trend_change_abs = trend_end - trend_start
    trend_change_pct = (trend_end / trend_start - 1.0) * 100.0
    n_years = (trend.index[-1] - trend.index[0]).days / 365.25
    trend_cagr_pct = ((trend_end / trend_start) ** (1.0 / n_years) - 1.0) * 100.0

    # 2. Phân tích Seasonal (chỉ số trung bình theo tháng 1..12)
    seasonal = result.seasonal
    seasonal_by_month = seasonal.groupby(seasonal.index.month).mean()
    peak_month = int(seasonal_by_month.idxmax())
    peak_val = float(seasonal_by_month.max())
    trough_month = int(seasonal_by_month.idxmin())
    trough_val = float(seasonal_by_month.min())
    seasonal_range_pct = (peak_val - trough_val) * 100.0

    # So sánh biên độ tuyệt đối năm đầu vs năm cuối để minh họa lý do chọn mô hình nhân
    yearly_amp = series.groupby(series.index.year).agg(lambda s: s.max() - s.min())
    first_year_amp = float(yearly_amp.iloc[0])
    last_year_amp = float(yearly_amp.iloc[-1])

    # 3. Phân tích Residual (kiểm tra có giống White Noise không)
    resid = result.resid.dropna()
    n_resid = len(resid)
    ci_95 = 1.96 / np.sqrt(n_resid)
    acf_vals = acf(resid, nlags=lags, fft=False)[1:]  # bỏ lag 0
    significant_lags = [
        (lag_idx + 1, round(float(val), 4))
        for lag_idx, val in enumerate(acf_vals)
        if abs(val) > ci_95
    ]

    lb_df = acorr_ljungbox(resid, lags=[12, 24], return_df=True)
    lb_p_12 = float(lb_df.loc[12, "lb_pvalue"])
    lb_p_24 = float(lb_df.loc[24, "lb_pvalue"])
    lb_stat_12 = float(lb_df.loc[12, "lb_stat"])
    lb_stat_24 = float(lb_df.loc[24, "lb_stat"])

    # Nhận xét tổng hợp dựa trên số liệu thực tế
    is_white_noise = (len(significant_lags) == 0) and (lb_p_12 > 0.05) and (lb_p_24 > 0.05)

    return {
        "n_obs": len(series),
        "start_date": series.index[0].strftime("%Y-%m"),
        "end_date": series.index[-1].strftime("%Y-%m"),
        "model": "multiplicative",
        "period": 12,
        "trend": {
            "start_date": trend.index[0].strftime("%Y-%m"),
            "end_date": trend.index[-1].strftime("%Y-%m"),
            "start_val": round(trend_start, 2),
            "end_val": round(trend_end, 2),
            "change_abs": round(trend_change_abs, 2),
            "change_pct": round(trend_change_pct, 2),
            "cagr_pct": round(trend_cagr_pct, 2),
            "n_missing_edges": int(result.trend.isna().sum()),
        },
        "seasonal": {
            "peak_month": peak_month,
            "peak_val": round(peak_val, 4),
            "trough_month": trough_month,
            "trough_val": round(trough_val, 4),
            "range_pct": round(seasonal_range_pct, 2),
            "first_year": int(yearly_amp.index[0]),
            "first_year_amp": round(first_year_amp, 2),
            "last_year": int(yearly_amp.index[-1]),
            "last_year_amp": round(last_year_amp, 2),
            "monthly_indices": {int(m): round(float(v), 4) for m, v in seasonal_by_month.items()},
        },
        "residual": {
            "n_valid": n_resid,
            "n_missing_edges": int(result.resid.isna().sum()),
            "mean": round(float(resid.mean()), 4),
            "std": round(float(resid.std(ddof=1)), 4),
            "min": round(float(resid.min()), 4),
            "max": round(float(resid.max()), 4),
            "lags_tested": lags,
            "ci_95": round(float(ci_95), 4),
            "n_significant_lags": len(significant_lags),
            "pct_significant_lags": round(len(significant_lags) / lags * 100.0, 2),
            "significant_lags": significant_lags,
            "ljung_box_12": {"stat": round(lb_stat_12, 4), "pvalue": lb_p_12},
            "ljung_box_24": {"stat": round(lb_stat_24, 4), "pvalue": lb_p_24},
            "is_white_noise": is_white_noise,
        },
    }


def print_summary(summary: dict[str, Any], decomp_path: Path, resid_acf_path: Path) -> None:
    """In tóm tắt kết quả phân tích Bài 3 ra console."""
    t = summary["trend"]
    s = summary["seasonal"]
    r = summary["residual"]

    print("=" * 72)
    print("BÀI TẬP 3: PHÂN RÃ CHUỖI THỜI GIAN (CLASSICAL MULTIPLICATIVE)")
    print("=" * 72)
    print(f"Dữ liệu: AirPassengers ({summary['start_date']} → {summary['end_date']}, n = {summary['n_obs']} tháng)")
    print(f"Mô hình: {summary['model']} | Chu kỳ (period) = {summary['period']} tháng")
    print()

    print("1. XU HƯỚNG (TREND)")
    print(
        f"   - Giai đoạn hợp lệ: {t['start_date']} → {t['end_date']} "
        f"(khuyết {t['n_missing_edges']} giá trị ở 2 biên)"
    )
    print(f"   - Giá trị Trend: {t['start_val']} → {t['end_val']} nghìn hành khách")
    print(f"   - Mức tăng: +{t['change_abs']} (+{t['change_pct']}%) | CAGR ≈ {t['cagr_pct']}%/năm")
    print("   => Kết luận: Xu hướng TĂNG rõ rệt, liên tục và gần như tuyến tính qua toàn giai đoạn.")
    print()

    print("2. MÙA VỤ (SEASONAL)")
    print(f"   - Đỉnh mùa vụ: Tháng {s['peak_month']} (chỉ số = {s['peak_val']}, cao hơn nền {(s['peak_val']-1)*100:+.2f}%)")
    print(f"   - Đáy mùa vụ:  Tháng {s['trough_month']} (chỉ số = {s['trough_val']}, thấp hơn nền {(s['trough_val']-1)*100:+.2f}%)")
    print(f"   - Biên độ chỉ số mùa vụ: {s['range_pct']:.2f}% so với mức nền")
    print(
        f"   - Biên độ dao động tuyệt đối: năm {s['first_year']} = {s['first_year_amp']:.0f} → "
        f"năm {s['last_year']} = {s['last_year_amp']:.0f} (phù hợp mô hình nhân)"
    )
    print("   => Kết luận: Tính mùa vụ MẠNH, ổn định và lặp lại đều theo chu kỳ 12 tháng.")
    print()

    print("3. PHẦN DƯ (RESIDUAL) & KIỂM TRA WHITE NOISE")
    print(f"   - Số quan sát hợp lệ: n = {r['n_valid']} (khuyết {r['n_missing_edges']} điểm biên)")
    print(f"   - Mean = {r['mean']:.4f} (kỳ vọng lý thuyết mô hình nhân ≈ 1.0) | Std = {r['std']:.4f}")
    print(f"   - Min = {r['min']:.4f} | Max = {r['max']:.4f}")
    print(f"   - Dải tin cậy 95% của ACF: ±{r['ci_95']:.4f}")
    print(
        f"   - Số lag vượt ngưỡng (trong {r['lags_tested']} lags): "
        f"{r['n_significant_lags']} ({r['pct_significant_lags']:.2f}%)"
    )
    if r["significant_lags"]:
        lags_str = ", ".join(f"lag {lag} ({val:+.4f})" for lag, val in r["significant_lags"])
        print(f"   - Các lag đáng kể: {lags_str}")
    print(
        f"   - Kiểm định Ljung-Box: "
        f"lag 12 (stat={r['ljung_box_12']['stat']:.2f}, p={r['ljung_box_12']['pvalue']:.2e}); "
        f"lag 24 (stat={r['ljung_box_24']['stat']:.2f}, p={r['ljung_box_24']['pvalue']:.2e})"
    )
    if r["is_white_noise"]:
        print("   => Kết luận: Residual GIỐNG White Noise (không còn tự tương quan có ý nghĩa).")
    else:
        print(
            "   => Kết luận: Residual CHƯA hoàn toàn là White Noise — vẫn còn một số lag tự tương quan "
            "vượt ngưỡng 95% và p-value Ljung-Box < 0.05, cho thấy cấu trúc mùa vụ/ngắn hạn vẫn còn sót lại."
        )
    print()
    print(f"Đã lưu biểu đồ phân rã:    {decomp_path}")
    print(f"Đã lưu biểu đồ ACF dư:     {resid_acf_path}")
    print("=" * 72)


def run(
    data_path: Path = DEFAULT_DATA_PATH,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    lags: int = 36,
) -> dict[str, Any]:
    """Chạy toàn bộ Bài tập 3 và trả về dictionary kết quả."""
    series = load_air_passengers(data_path)
    result = seasonal_decompose(series, model="multiplicative", period=12)

    decomp_path = images_dir / "04_decomposition.png"
    resid_acf_path = images_dir / "05_residual_acf.png"

    plot_decomposition(result, decomp_path)
    plot_residual_acf(result.resid.dropna(), resid_acf_path, lags=lags)

    summary = analyze_decomposition(series, result, lags=lags)
    summary["images"] = {
        "decomposition": str(decomp_path),
        "residual_acf": str(resid_acf_path),
    }

    print_summary(summary, decomp_path, resid_acf_path)
    return summary


if __name__ == "__main__":
    run()
