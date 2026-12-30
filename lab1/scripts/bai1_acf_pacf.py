"""Bài tập 1 (Chương 2): Tải dữ liệu, tính và phân tích ACF/PACF (40 lags)."""

from io import StringIO
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf

LAB1_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = LAB1_DIR / "data" / "raw" / "AirPassengers.csv"
IMAGES_DIR = LAB1_DIR / "docs" / "images"
N_LAGS = 40

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def run(
    data_path: Path = DATA_PATH,
    images_dir: Path = IMAGES_DIR,
    lags: int = N_LAGS,
    logger=None,
) -> dict:
    """Đọc AirPassengers.csv, vẽ chuỗi gốc & ACF/PACF và trả về kết quả Bài 1."""
    csv_path = Path(data_path)
    out_dir = Path(images_dir)

    if not csv_path.is_file():
        raise FileNotFoundError(f"AirPassengers data file not found: {csv_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(csv_path)
    required_columns = {"Month", "#Passengers"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV is missing required columns: {missing}")
    if data.empty:
        raise ValueError(f"CSV has no data rows: {csv_path}")

    data["Month"] = pd.to_datetime(data["Month"], format="%Y-%m", errors="raise")
    data["#Passengers"] = pd.to_numeric(data["#Passengers"], errors="raise")
    data = data.sort_values("Month").reset_index(drop=True)

    indexed_df = data.set_index("Month")
    series = indexed_df["#Passengers"].astype(float)
    inferred_freq = pd.infer_freq(series.index)
    if inferred_freq:
        series.index.freq = inferred_freq

    if series.isna().any():
        raise ValueError("#Passengers contains missing values; no rows were dropped or filled.")
    if len(series) <= lags:
        raise ValueError(
            f"ACF/PACF with {lags} lags requires more than {lags} observations; "
            f"found {len(series)}."
        )

    info_buf = StringIO()
    indexed_df.info(buf=info_buf)

    # 1. Vẽ biểu đồ chuỗi gốc
    raw_series_path = out_dir / "01_raw_series.png"
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(series.index, series.values, color="#1f77b4", linewidth=1.6, marker="o", markersize=2.8)
    ax.set_title("Chuỗi thời gian gốc: Số hành khách hàng không (1949–1960)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Thời gian (Năm)")
    ax.set_ylabel("Số hành khách (nghìn người)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(raw_series_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Tính ACF và PACF kèm dải tin cậy 95%
    acf_vals, acf_ci = acf(series, nlags=lags, alpha=0.05, result_object=False)
    pacf_vals, pacf_ci = pacf(series, nlags=lags, alpha=0.05, method="ywm")

    acf_half_band = acf_ci[:, 1] - acf_vals
    pacf_half_band = pacf_ci[:, 1] - pacf_vals

    acf_sig_lags = [int(k) for k in range(1, lags + 1) if abs(acf_vals[k]) > acf_half_band[k]]
    pacf_sig_lags = [int(k) for k in range(1, lags + 1) if abs(pacf_vals[k]) > pacf_half_band[k]]
    top_pacf = sorted(
        [(int(k), round(float(pacf_vals[k]), 4)) for k in pacf_sig_lags],
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:5]

    # 3. Vẽ biểu đồ ACF & PACF đến `lags` độ trễ
    acf_pacf_path = out_dir / "02_acf_pacf.png"
    fig, (acf_ax, pacf_ax) = plt.subplots(1, 2, figsize=(14, 5))
    plot_acf(series, lags=lags, ax=acf_ax, title=f"Biểu đồ ACF ({lags} lags, CI 95%)")
    plot_pacf(series, lags=lags, ax=pacf_ax, method="ywm", title=f"Biểu đồ PACF ({lags} lags, CI 95%)")
    acf_ax.set_xlabel("Độ trễ (Lag - tháng)")
    acf_ax.set_ylabel("Hệ số tự tương quan (ACF)")
    acf_ax.grid(True, linestyle="--", alpha=0.35)
    pacf_ax.set_xlabel("Độ trễ (Lag - tháng)")
    pacf_ax.set_ylabel("Tự tương quan riêng phần (PACF)")
    pacf_ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(acf_pacf_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    key_lags = [1, 2, 3, 6, 12, 13, 24, 36]
    acf_key = {str(k): round(float(acf_vals[k]), 4) for k in key_lags if k <= lags}
    pacf_key = {str(k): round(float(pacf_vals[k]), 4) for k in key_lags if k <= lags}
    pacf_ci_bound = round(float(pacf_half_band[1]), 4)

    top_pacf_text = ", ".join(f"lag {lag} ({val:+.4f})" for lag, val in top_pacf)
    conclusion = {
        "tu_tuong_quan": (
            f"Chuỗi có tự tương quan RẤT MẠNH: {len(acf_sig_lags)}/{lags} lag ACF và "
            f"{len(pacf_sig_lags)}/{lags} lag PACF vượt dải tin cậy 95% (ACF(1) = {acf_key['1']:.4f})."
        ),
        "xu_huong_mua_vu": (
            f"ACF giảm chậm kéo dài thể hiện xu hướng (trend) tăng mạnh và không dừng; "
            f"đồng thời các đỉnh chu kỳ lặp lại tại lag 12 ({acf_key['12']:.4f}), "
            f"lag 24 ({acf_key['24']:.4f}), lag 36 ({acf_key['36']:.4f}) xác nhận mùa vụ chu kỳ 12 tháng."
        ),
        "lag_quan_trong": (
            f"Theo PACF (ngưỡng ±{pacf_ci_bound}), các độ trễ ảnh hưởng trực tiếp mạnh nhất là: "
            f"{top_pacf_text} — nổi bật là lag 1 (ngắn hạn tháng trước) và lag 13 (liên hệ chu kỳ năm)."
        ),
    }

    dataset_info = {
        "file_name": csv_path.name,
        "shape": list(data.shape),
        "columns": data.columns.tolist(),
        "head_text": data.head(5).to_string(index=False),
        "info_text": info_buf.getvalue().strip(),
        "describe_text": indexed_df.describe().to_string(),
        "missing_raw": {k: int(v) for k, v in data.isna().sum().items()},
        "count": int(series.count()),
        "start_date": series.index.min().strftime("%Y-%m"),
        "end_date": series.index.max().strftime("%Y-%m"),
        "freq": inferred_freq or "unknown",
        "min": round(float(series.min()), 2),
        "min_date": series.idxmin().strftime("%Y-%m"),
        "max": round(float(series.max()), 2),
        "max_date": series.idxmax().strftime("%Y-%m"),
        "mean": round(float(series.mean()), 2),
        "std": round(float(series.std()), 2),
        "median": round(float(series.median()), 2),
        "q1": round(float(series.quantile(0.25)), 2),
        "q3": round(float(series.quantile(0.75)), 2),
    }

    result = {
        "dataset": dataset_info,
        "lags": lags,
        "acf_key": acf_key,
        "pacf_key": pacf_key,
        "acf_sig_count": len(acf_sig_lags),
        "acf_sig_lags": acf_sig_lags,
        "pacf_sig_count": len(pacf_sig_lags),
        "pacf_sig_lags": pacf_sig_lags,
        "top_pacf_lags": top_pacf,
        "pacf_ci_bound": pacf_ci_bound,
        "conclusion": conclusion,
        "images": {
            "raw_series": str(raw_series_path),
            "acf_pacf": str(acf_pacf_path),
        },
    }

    if logger is not None:
        logger.info("Bài 1 hoàn thành: đã xuất 2 biểu đồ vào %s", out_dir)

    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    res = run()
    ds = res["dataset"]
    c = res["conclusion"]

    print("=" * 65)
    print("BÀI TẬP 1: TÍNH VÀ PHÂN TÍCH ACF / PACF (40 LAGS)")
    print("=" * 65)
    print("Xem trước dữ liệu (head 5):")
    print(ds["head_text"])
    print("\nThông tin bảng dữ liệu (info):")
    print(ds["info_text"])
    print("\nThống kê mô tả (describe):")
    print(ds["describe_text"])
    print(
        f"\nThống kê: n={ds['count']} ({ds['start_date']} -> {ds['end_date']}, freq={ds['freq']}) | "
        f"min={ds['min']} ({ds['min_date']}) | max={ds['max']} ({ds['max_date']}) | "
        f"mean={ds['mean']} | std={ds['std']}"
    )
    print(f"ACF tiêu biểu : {res['acf_key']}")
    print(f"PACF tiêu biểu: {res['pacf_key']}")
    print(f"Top 5 PACF    : {res['top_pacf_lags']}")
    print("\n=== KẾT LUẬN BÀI TẬP 1 ===")
    print(f"1. Tự tương quan : {c['tu_tuong_quan']}")
    print(f"2. Xu hướng/Mùa  : {c['xu_huong_mua_vu']}")
    print(f"3. Lag quan trọng: {c['lag_quan_trong']}")
    print(f"\nĐã lưu: {res['images']['raw_series']}")
    print(f"Đã lưu: {res['images']['acf_pacf']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
