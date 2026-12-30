from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAB2_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = LAB2_DIR / "data" / "raw" / "a10.csv"
IMAGES_DIR = LAB2_DIR / "docs" / "images"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_data(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date").asfreq("MS")
    df["value"] = pd.to_numeric(df["value"], errors="raise")
    return df


def plot_raw_series(series, output_path=IMAGES_DIR / "01_a10_raw_series.png"):
    rolling_mean = series.rolling(window=12).mean()
    rolling_std = series.rolling(window=12).std()

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1]},
    )

    ax1.plot(series.index, series.values, color="#1f77b4", linewidth=1.7, label="Doanh số gốc (a10)")
    ax1.plot(rolling_mean.index, rolling_mean.values, color="#d62728", linewidth=2.2, label="Rolling Mean (12 tháng)")
    ax1.set_title("Chuỗi thời gian doanh số bán lẻ theo tháng — Dataset a10 (1991–2008)")
    ax1.set_ylabel("Doanh số (value)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(rolling_std.index, rolling_std.values, color="#2ca02c", linewidth=1.9, label="Rolling Std (12 tháng)")
    ax2.fill_between(rolling_std.index, 0, rolling_std.values, color="#2ca02c", alpha=0.15)
    ax2.set_title("Độ lệch chuẩn trượt 12 tháng (kiểm tra biến động phương sai)")
    ax2.set_xlabel("Thời gian (Năm)")
    ax2.set_ylabel("Độ lệch chuẩn")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return rolling_mean, rolling_std


def compute_eda_metrics(series, rolling_mean, rolling_std):
    monthly_avg = series.groupby(series.index.month).mean()
    yearly_mean = series.groupby(series.index.year).mean()
    full_years = series.groupby(series.index.year).filter(lambda s: len(s) == 12)
    full_yearly_mean = full_years.groupby(full_years.index.year).mean()
    full_yearly_amp = full_years.groupby(full_years.index.year).agg(lambda s: s.max() - s.min())

    first_full_year = int(full_yearly_mean.index.min())
    last_full_year = int(full_yearly_mean.index.max())

    x = np.arange(len(series))
    slope = float(np.polyfit(x, series.values, 1)[0])

    peak_month = int(monthly_avg.idxmax())
    trough_month = int(monthly_avg.idxmin())

    return {
        "n_obs": int(len(series)),
        "missing_count": int(series.isna().sum()),
        "freq": str(series.index.freqstr or "MS"),
        "start_date": series.index.min().strftime("%Y-%m-%d"),
        "end_date": series.index.max().strftime("%Y-%m-%d"),
        "min_val": round(float(series.min()), 4),
        "min_date": series.idxmin().strftime("%Y-%m-%d"),
        "max_val": round(float(series.max()), 4),
        "max_date": series.idxmax().strftime("%Y-%m-%d"),
        "mean_val": round(float(series.mean()), 4),
        "std_val": round(float(series.std()), 4),
        "linear_slope_per_month": round(slope, 4),
        "first_full_year": first_full_year,
        "last_full_year": last_full_year,
        "mean_first_full_year": round(float(full_yearly_mean.loc[first_full_year]), 2),
        "mean_last_full_year": round(float(full_yearly_mean.loc[last_full_year]), 2),
        "growth_ratio": round(float(full_yearly_mean.loc[last_full_year] / full_yearly_mean.loc[first_full_year]), 2),
        "amp_first_full_year": round(float(full_yearly_amp.loc[first_full_year]), 2),
        "amp_last_full_year": round(float(full_yearly_amp.loc[last_full_year]), 2),
        "rolling_mean_start": round(float(rolling_mean.dropna().iloc[0]), 2),
        "rolling_mean_end": round(float(rolling_mean.dropna().iloc[-1]), 2),
        "rolling_std_start": round(float(rolling_std.dropna().iloc[0]), 2),
        "rolling_std_end": round(float(rolling_std.dropna().iloc[-1]), 2),
        "peak_month": peak_month,
        "peak_month_avg": round(float(monthly_avg.loc[peak_month]), 2),
        "trough_month": trough_month,
        "trough_month_avg": round(float(monthly_avg.loc[trough_month]), 2),
        "yearly_count": int(len(yearly_mean)),
    }


def build_answers(metrics):
    return {
        "xu_huong": (
            f"Có xu hướng tăng dài hạn rất rõ rệt. Trong giai đoạn {metrics['start_date']} đến "
            f"{metrics['end_date']} ({metrics['n_obs']} tháng), giá trị tăng từ đáy {metrics['min_val']} "
            f"({metrics['min_date']}) lên đỉnh {metrics['max_val']} ({metrics['max_date']}). "
            f"Trung bình năm đầy đủ tăng từ {metrics['mean_first_full_year']} ({metrics['first_full_year']}) "
            f"lên {metrics['mean_last_full_year']} ({metrics['last_full_year']}), gấp {metrics['growth_ratio']} lần; "
            f"đường Rolling Mean 12 tháng đi lên liên tục từ {metrics['rolling_mean_start']} lên "
            f"{metrics['rolling_mean_end']} (độ dốc tuyến tính ≈ +{metrics['linear_slope_per_month']}/tháng)."
        ),
        "mua_vu": (
            f"Có dấu hiệu mùa vụ rất mạnh theo chu kỳ 12 tháng. Mỗi năm chuỗi đều tạo đỉnh nhọn rõ rệt "
            f"vào Tháng {metrics['peak_month']} (trung bình {metrics['peak_month_avg']}), ngay sau đó "
            f"giảm mạnh xuống đáy vào Tháng {metrics['trough_month']} (trung bình {metrics['trough_month_avg']}) "
            f"rồi tăng dần đến cuối năm. Ngoài ra, biên độ mùa vụ mở rộng rõ theo thời gian "
            f"(từ {metrics['amp_first_full_year']} năm {metrics['first_full_year']} lên "
            f"{metrics['amp_last_full_year']} năm {metrics['last_full_year']}), thể hiện tính mùa vụ nhân."
        ),
        "tinh_dung": (
            f"Chuỗi gần như chắc chắn KHÔNG dừng. Cả trung bình trượt 12 tháng "
            f"({metrics['rolling_mean_start']} -> {metrics['rolling_mean_end']}) lẫn độ lệch chuẩn trượt "
            f"12 tháng ({metrics['rolling_std_start']} -> {metrics['rolling_std_end']}) đều tăng mạnh theo "
            f"thời gian, vi phạm đồng thời giả định trung bình không đổi và phương sai không đổi của chuỗi dừng. "
            f"Cần kiểm định ADF ở Bài 2 và lấy sai phân (d >= 1) ở Bài 3 trước khi dựng mô hình ARIMA."
        ),
    }


def run(data_path=DATA_PATH, images_dir=IMAGES_DIR, logger=None):
    df = load_data(data_path)
    series = df["value"]

    img_path = Path(images_dir) / "01_a10_raw_series.png"
    rolling_mean, rolling_std = plot_raw_series(series, output_path=img_path)

    metrics = compute_eda_metrics(series, rolling_mean, rolling_std)
    info_buf = StringIO()
    df.info(buf=info_buf)
    metrics["head_text"] = df.head(5).to_string()
    metrics["info_text"] = info_buf.getvalue().strip()
    metrics["describe_text"] = df.describe().to_string()
    answers = build_answers(metrics)

    result = {
        "metrics": metrics,
        "answers": answers,
        "images": {"raw_series": str(img_path)},
    }

    if logger is not None:
        logger.info("Bài 1 EDA hoàn thành: đã xuất %s", img_path)

    return result


if __name__ == "__main__":
    output = run()
    m = output["metrics"]
    a = output["answers"]

    print("=== LAB 2 - BÀI 1: KHÁM PHÁ DỮ LIỆU (EDA - a10.csv) ===")
    print(f"- Số quan sát: {m['n_obs']} tháng | Missing: {m['missing_count']} | Tần suất: {m['freq']}")
    print(f"- Phạm vi: {m['start_date']} -> {m['end_date']}")
    print(f"- Min: {m['min_val']} ({m['min_date']}) | Max: {m['max_val']} ({m['max_date']})")
    print(f"- Mean: {m['mean_val']} | Std: {m['std_val']}")
    print(f"- TB năm đầy đủ: {m['first_full_year']} = {m['mean_first_full_year']} -> {m['last_full_year']} = {m['mean_last_full_year']} (gấp {m['growth_ratio']}x)")
    print(f"- Rolling Mean (12T): {m['rolling_mean_start']} -> {m['rolling_mean_end']}")
    print(f"- Rolling Std (12T): {m['rolling_std_start']} -> {m['rolling_std_end']}")
    print(f"- Cao điểm TB: Tháng {m['peak_month']} ({m['peak_month_avg']}) | Thấp điểm TB: Tháng {m['trough_month']} ({m['trough_month_avg']})")
    print("\n=== XEM TRƯỚC DỮ LIỆU SAU KHI ĐẶT DATE LÀM INDEX (head 5) ===")
    print(m["head_text"])
    print("\n=== THÔNG TIN CẤU TRÚC (df.info) ===")
    print(m["info_text"])
    print("\n=== THỐNG KÊ MÔ TẢ (df.describe) ===")
    print(m["describe_text"])
    print("\n=== TRẢ LỜI CÂU HỎI ===")
    print(f"1. Chuỗi có xu hướng không?\n   {a['xu_huong']}")
    print(f"2. Có dấu hiệu mùa vụ không?\n   {a['mua_vu']}")
    print(f"3. Chuỗi có khả năng dừng không?\n   {a['tinh_dung']}")
    print(f"\n- Biểu đồ đã lưu tại: {output['images']['raw_series']}")
