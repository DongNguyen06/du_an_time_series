from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

LAB1_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = LAB1_DIR / "data" / "raw" / "AirPassengers.csv"
IMAGES_DIR = LAB1_DIR / "docs" / "images"

MONTH_LABELS = [f"T{m}" for m in range(1, 13)]


def setup_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def load_data(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m")
    df = df.sort_values("Month").set_index("Month")
    df["#Passengers"] = pd.to_numeric(df["#Passengers"], errors="raise")
    return df


def plot_line_and_rolling(series, window=12, output_path=IMAGES_DIR / "08_rolling_mean_std.png"):
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 7.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1]},
    )

    ax1.plot(series.index, series.values, color="#1f77b4", linewidth=1.8, label="Chuỗi gốc (#Passengers)")
    ax1.plot(rolling_mean.index, rolling_mean.values, color="#d62728", linewidth=2.2, label=f"Rolling Mean (window={window})")
    ax1.fill_between(
        series.index,
        (rolling_mean - rolling_std).values,
        (rolling_mean + rolling_std).values,
        color="#ff7f0e",
        alpha=0.18,
        label=f"Khoảng ±1 Rolling Std (window={window})",
    )
    ax1.set_title("Biểu đồ chuỗi AirPassengers kèm Rolling Mean & Rolling Std (window=12)")
    ax1.set_ylabel("Số hành khách (nghìn người)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(rolling_std.index, rolling_std.values, color="#2ca02c", linewidth=2.0, label=f"Rolling Std (window={window})")
    ax2.fill_between(rolling_std.index, 0, rolling_std.values, color="#2ca02c", alpha=0.15)
    ax2.set_title(f"Độ lệch chuẩn trượt — Rolling Std (window={window})")
    ax2.set_xlabel("Thời gian (Năm)")
    ax2.set_ylabel("Độ lệch chuẩn (nghìn người)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)

    return rolling_mean, rolling_std


def plot_seasonal_by_month(series, output_path=IMAGES_DIR / "09_seasonal_plot.png"):
    pivot = (
        series.to_frame(name="passengers")
        .assign(year=series.index.year, month=series.index.month)
        .pivot(index="month", columns="year", values="passengers")
    )

    years = list(pivot.columns)
    colors = plt.cm.viridis(np.linspace(0.05, 0.92, len(years)))

    fig, ax = plt.subplots(figsize=(12, 6))
    for year, color in zip(years, colors):
        ax.plot(pivot.index, pivot[year], marker="o", markersize=4, linewidth=1.8, color=color, label=str(year))

    monthly_avg = pivot.mean(axis=1)
    ax.plot(
        pivot.index,
        monthly_avg,
        color="#111111",
        linestyle="--",
        linewidth=2.4,
        marker="s",
        markersize=5,
        label="Trung bình 1949–1960",
    )
    ax.axvspan(6.5, 8.5, color="#ff9800", alpha=0.10, label="Cao điểm hè (T7–T8)")

    ax.set_title("Biểu đồ mùa vụ theo tháng (Seasonal Plot: 1949–1960)")
    ax.set_xlabel("Tháng trong năm")
    ax.set_ylabel("Số hành khách (nghìn người)")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_LABELS)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Năm", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, frameon=True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)

    return pivot


def plot_seasonality_heatmap(pivot, output_path=IMAGES_DIR / "10_heatmap_seasonality.png"):
    heatmap_df = pivot.copy()
    heatmap_df.index = MONTH_LABELS

    fig, ax = plt.subplots(figsize=(12, 6.5))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        linewidths=0.5,
        linecolor="#ffffff",
        cbar_kws={"label": "Số hành khách (nghìn người)"},
        ax=ax,
    )
    ax.set_title("Heatmap tính mùa vụ của AirPassengers (Tháng × Năm)")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Tháng")
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def compute_summary_metrics(series, rolling_mean, rolling_std, pivot):
    yearly_mean = pivot.mean(axis=0)
    yearly_amp = pivot.max(axis=0) - pivot.min(axis=0)
    monthly_mean = pivot.mean(axis=1)

    rolling_z = (series - rolling_mean) / rolling_std
    anomalies = series[rolling_z.abs() > 2.5]

    n_years = len(yearly_mean) - 1
    cagr_pct = ((yearly_mean.iloc[-1] / yearly_mean.iloc[0]) ** (1 / n_years) - 1) * 100

    yoy_growth = yearly_mean.pct_change().dropna() * 100
    slowest_year = int(yoy_growth.idxmin())
    fastest_year = int(yoy_growth.idxmax())

    return {
        "n_obs": int(len(series)),
        "start_date": series.index.min().strftime("%Y-%m"),
        "end_date": series.index.max().strftime("%Y-%m"),
        "min_val": int(series.min()),
        "min_date": series.idxmin().strftime("%Y-%m"),
        "max_val": int(series.max()),
        "max_date": series.idxmax().strftime("%Y-%m"),
        "mean_1949": round(float(yearly_mean.loc[1949]), 2),
        "mean_1960": round(float(yearly_mean.loc[1960]), 2),
        "growth_ratio": round(float(yearly_mean.loc[1960] / yearly_mean.loc[1949]), 2),
        "cagr_pct": round(float(cagr_pct), 2),
        "rolling_mean_start": round(float(rolling_mean.dropna().iloc[0]), 2),
        "rolling_mean_end": round(float(rolling_mean.dropna().iloc[-1]), 2),
        "rolling_std_start": round(float(rolling_std.dropna().iloc[0]), 2),
        "rolling_std_end": round(float(rolling_std.dropna().iloc[-1]), 2),
        "amp_1949": int(yearly_amp.loc[1949]),
        "amp_1960": int(yearly_amp.loc[1960]),
        "peak_month_1": int(monthly_mean.idxmax()),
        "peak_month_1_avg": round(float(monthly_mean.max()), 2),
        "peak_month_2": int(monthly_mean.nlargest(2).index[1]),
        "peak_month_2_avg": round(float(monthly_mean.nlargest(2).iloc[1]), 2),
        "trough_month": int(monthly_mean.idxmin()),
        "trough_month_avg": round(float(monthly_mean.min()), 2),
        "slowest_yoy_year": slowest_year,
        "slowest_yoy_pct": round(float(yoy_growth.loc[slowest_year]), 2),
        "fastest_yoy_year": fastest_year,
        "fastest_yoy_pct": round(float(yoy_growth.loc[fastest_year]), 2),
        "rolling_z_anomaly_count": int(len(anomalies)),
        "rolling_z_anomalies": {idx.strftime("%Y-%m"): int(val) for idx, val in anomalies.items()},
    }


def build_conclusion(metrics):
    xu_huong = (
        f"Chuỗi AirPassengers ({metrics['start_date']} đến {metrics['end_date']}, "
        f"{metrics['n_obs']} tháng) có xu hướng tăng dài hạn rất rõ rệt và liên tục: "
        f"trung bình năm tăng từ {metrics['mean_1949']} nghìn lượt (1949) lên "
        f"{metrics['mean_1960']} nghìn lượt (1960), gấp {metrics['growth_ratio']} lần "
        f"(CAGR ≈ {metrics['cagr_pct']}%/năm). Đường Rolling Mean (window=12) tăng từ "
        f"{metrics['rolling_mean_start']} lên {metrics['rolling_mean_end']}, "
        f"cho thấy chuỗi không dừng theo trung bình."
    )

    mua_vu = (
        f"Tính mùa vụ lặp lại đều đặn theo chu kỳ 12 tháng: cao điểm rơi vào mùa hè "
        f"(Tháng {metrics['peak_month_1']} trung bình {metrics['peak_month_1_avg']}, kỷ lục "
        f"{metrics['max_val']} vào {metrics['max_date']}; Tháng {metrics['peak_month_2']} "
        f"trung bình {metrics['peak_month_2_avg']}), có nhịp tăng phụ ở Tháng 3 và Tháng 12, "
        f"thấp điểm rơi vào Tháng {metrics['trough_month']} (trung bình {metrics['trough_month_avg']}, "
        f"đáy {metrics['min_val']} vào {metrics['min_date']}). Rolling Std (window=12) tăng từ "
        f"{metrics['rolling_std_start']} lên {metrics['rolling_std_end']} và biên độ mùa vụ mở rộng "
        f"từ {metrics['amp_1949']} (1949) lên {metrics['amp_1960']} (1960), thể hiện tính mùa vụ nhân."
    )

    bat_thuong = (
        f"Không phát hiện điểm ngoại lai đột biến trên dữ liệu gốc "
        f"({metrics['rolling_z_anomaly_count']} điểm vượt |Rolling Z-score| > 2.5). "
        f"Điểm đáng chú ý là năm {metrics['slowest_yoy_year']} tăng trưởng chậm lại "
        f"(+{metrics['slowest_yoy_pct']}% YoY, thấp nhất giai đoạn 1949–1960) trước khi tăng tốc "
        f"trở lại vào 1959–1960."
    )

    ket_luan_chung = (
        "Dữ liệu sạch, xu hướng tăng và mùa vụ nhân 12 tháng rất rõ, "
        "phù hợp để xây dựng mô hình dự báo (như SARIMA kèm biến đổi log/Box-Cox hoặc Holt-Winters nhân)."
    )

    return {
        "xu_huong": xu_huong,
        "mua_vu": mua_vu,
        "bat_thuong": bat_thuong,
        "ket_luan_chung": ket_luan_chung,
    }


def run(data_path=DATA_PATH, images_dir=IMAGES_DIR, logger=None):
    setup_style()
    df = load_data(data_path)
    series = df["#Passengers"]

    img_rolling = images_dir / "08_rolling_mean_std.png"
    img_seasonal = images_dir / "09_seasonal_plot.png"
    img_heatmap = images_dir / "10_heatmap_seasonality.png"

    rolling_mean, rolling_std = plot_line_and_rolling(series, window=12, output_path=img_rolling)
    pivot = plot_seasonal_by_month(series, output_path=img_seasonal)
    plot_seasonality_heatmap(pivot, output_path=img_heatmap)

    metrics = compute_summary_metrics(series, rolling_mean, rolling_std, pivot)
    conclusion = build_conclusion(metrics)

    result = {
        "metrics": metrics,
        "conclusion": conclusion,
        "images": {
            "rolling_mean_std": str(img_rolling),
            "seasonal_plot": str(img_seasonal),
            "heatmap_seasonality": str(img_heatmap),
        },
    }

    if logger is not None:
        logger.info("Bài 5 hoàn thành: đã xuất 3 biểu đồ vào %s", images_dir)

    return result


if __name__ == "__main__":
    output = run()
    m = output["metrics"]
    c = output["conclusion"]

    print("=== BÀI TẬP 5: TRỰC QUAN HÓA DỮ LIỆU CHUỖI THỜI GIAN ===")
    print(f"- Phạm vi: {m['start_date']} -> {m['end_date']} ({m['n_obs']} tháng)")
    print(f"- Min: {m['min_val']} ({m['min_date']}) | Max: {m['max_val']} ({m['max_date']})")
    print(f"- Trung bình năm: 1949 = {m['mean_1949']} -> 1960 = {m['mean_1960']} (gấp {m['growth_ratio']}x, CAGR = {m['cagr_pct']}%)")
    print(f"- Rolling Mean (w=12): {m['rolling_mean_start']} -> {m['rolling_mean_end']}")
    print(f"- Rolling Std (w=12): {m['rolling_std_start']} -> {m['rolling_std_end']}")
    print(f"- Biên độ mùa vụ: 1949 = {m['amp_1949']} -> 1960 = {m['amp_1960']}")
    print(f"- Cao điểm TB: T{m['peak_month_1']} ({m['peak_month_1_avg']}), T{m['peak_month_2']} ({m['peak_month_2_avg']}) | Thấp điểm: T{m['trough_month']} ({m['trough_month_avg']})")
    print(f"- Tăng trưởng YoY: chậm nhất {m['slowest_yoy_year']} ({m['slowest_yoy_pct']}%), nhanh nhất {m['fastest_yoy_year']} ({m['fastest_yoy_pct']}%)")
    print(f"- Bất thường cục bộ (|Rolling Z-score| > 2.5): {m['rolling_z_anomaly_count']} điểm")
    print("\n=== KẾT LUẬN ===")
    print(f"1. Xu hướng: {c['xu_huong']}")
    print(f"2. Mùa vụ: {c['mua_vu']}")
    print(f"3. Bất thường: {c['bat_thuong']}")
    print(f"4. Đánh giá chung: {c['ket_luan_chung']}")
