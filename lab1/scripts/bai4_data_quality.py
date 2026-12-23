"""Bài tập 4 (Chương 2): Kiểm tra và xử lý chất lượng dữ liệu (Missing & Outliers).

Giữ đúng bộ vị trí giả lập của nhóm (7 điểm NaN và 2 điểm outlier * 1.6),
chuẩn hóa thành module .py có hàm run() trả về dict phục vụ Bài 6 và run_lab1.py.
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAB1_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = LAB1_DIR / "data" / "raw" / "AirPassengers.csv"
IMAGES_DIR = LAB1_DIR / "docs" / "images"

MISSING_POSITIONS = [10, 25, 55, 56, 57, 80, 120]
OUTLIER_POSITIONS = [40, 100]
OUTLIER_FACTOR = 1.6

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_series(data_path: Path = DATA_PATH) -> pd.Series:
    """Đọc AirPassengers.csv thành Series có DatetimeIndex đều theo tháng."""
    csv_path = Path(data_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {csv_path}")

    df = pd.read_csv(csv_path)
    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m", errors="raise")
    df = df.sort_values("Month").set_index("Month")
    series = pd.to_numeric(df["#Passengers"], errors="raise").asfreq("MS").astype(float)
    return series


def _detect_outliers(
    series: pd.Series,
    window: int = 12,
    z_thresh: float = 3.0,
    roll_k: float = 3.0,
) -> dict:
    """Phát hiện outlier bằng 3 phương pháp: Z-score, IQR và Rolling mean/std (12 tháng láng giềng)."""
    z_scores = (series - series.mean()) / series.std()
    z_mask = z_scores.abs() > z_thresh

    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_mask = (series < iqr_low) | (series > iqr_high)

    # Tính rolling mean/std trên cửa sổ đối xứng (loại chính điểm đang xét để tránh tự kéo lệch std)
    half = window // 2
    vals = series.to_numpy()
    n = len(vals)
    r_means = np.empty(n, dtype=float)
    r_stds = np.empty(n, dtype=float)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        neighbors = np.concatenate([vals[lo:i], vals[i + 1 : hi]])
        r_means[i] = neighbors.mean()
        r_stds[i] = neighbors.std(ddof=1)

    roll_mean = pd.Series(r_means, index=series.index)
    roll_std = pd.Series(r_stds, index=series.index)
    roll_upper = roll_mean + roll_k * roll_std
    roll_lower = roll_mean - roll_k * roll_std
    roll_mask = (series > roll_upper) | (series < roll_lower)

    return {
        "z_dates": [d.strftime("%Y-%m") for d in series.index[z_mask]],
        "z_max_abs": round(float(z_scores.abs().max()), 3),
        "iqr_dates": [d.strftime("%Y-%m") for d in series.index[iqr_mask]],
        "iqr_bounds": [round(float(iqr_low), 2), round(float(iqr_high), 2)],
        "roll_mask": roll_mask,
        "roll_dates": [d.strftime("%Y-%m") for d in series.index[roll_mask]],
        "roll_mean": roll_mean,
        "roll_upper": roll_upper,
        "roll_lower": roll_lower,
    }


def run(
    data_path: Path = DATA_PATH,
    images_dir: Path = IMAGES_DIR,
    window: int = 12,
    logger=None,
) -> dict:
    """Chạy toàn bộ Bài tập 4: Missing (ffill vs interpolation) và Outliers (trước & sau)."""
    out_dir = Path(images_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    series = load_series(data_path)

    # =====================================================
    # PHẦN A: Giả lập & xử lý Missing Values (7 điểm NaN)
    # =====================================================
    raw_missing_count = int(series.isna().sum())
    s_missing = series.copy()
    missing_dates = series.index[MISSING_POSITIONS]
    s_missing.iloc[MISSING_POSITIONS] = np.nan
    sim_missing_count = int(s_missing.isna().sum())

    s_ffill = s_missing.ffill()
    s_interp = s_missing.interpolate(method="time")

    actual_m = series.loc[missing_dates]
    ffill_m = s_ffill.loc[missing_dates]
    interp_m = s_interp.loc[missing_dates]

    ffill_mae = float(np.mean(np.abs(actual_m - ffill_m)))
    ffill_rmse = float(np.sqrt(np.mean((actual_m - ffill_m) ** 2)))
    interp_mae = float(np.mean(np.abs(actual_m - interp_m)))
    interp_rmse = float(np.sqrt(np.mean((actual_m - interp_m) ** 2)))

    missing_rows = [
        {
            "date": d.strftime("%Y-%m"),
            "actual": round(float(actual_m.loc[d]), 2),
            "ffill": round(float(ffill_m.loc[d]), 2),
            "interp": round(float(interp_m.loc[d]), 2),
        }
        for d in missing_dates
    ]

    missing_img = out_dir / "06_missing_handling.png"
    fig, axes = plt.subplots(3, 1, figsize=(12, 10.6))

    axes[0].plot(series.index, series.values, color="#999999", linestyle="--", linewidth=1.2, label="Dữ liệu gốc")
    axes[0].plot(s_missing.index, s_missing.values, color="#1f77b4", linewidth=1.8, label="Chuỗi bị thiếu (NaN)")
    axes[0].scatter(missing_dates, actual_m.values, color="#d62728", s=45, zorder=5, label=f"Vị trí bị che ({sim_missing_count} điểm)")
    axes[0].set_title(
        f"Trước xử lý Missing: Giả lập {sim_missing_count} điểm NaN (4 điểm lẻ + 1 đoạn 3 tháng 1953-08→10)",
        fontweight="bold",
    )
    axes[0].set_ylabel("Số hành khách")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left")

    axes[1].plot(series.index, series.values, color="#999999", linestyle="--", linewidth=1.1, label="Dữ liệu gốc")
    axes[1].plot(s_ffill.index, s_ffill.values, color="#ff7f0e", linewidth=1.6, alpha=0.9, label=f"Forward-fill (MAE={ffill_mae:.2f})")
    axes[1].plot(s_interp.index, s_interp.values, color="#2ca02c", linewidth=1.6, alpha=0.9, label=f"Interpolation (MAE={interp_mae:.2f})")
    axes[1].scatter(missing_dates, ffill_m.values, color="#ff7f0e", marker="s", s=38, zorder=5, label=f"{sim_missing_count} điểm điền Forward-fill")
    axes[1].scatter(missing_dates, interp_m.values, color="#2ca02c", marker="^", s=46, zorder=6, label=f"{sim_missing_count} điểm điền Interpolation")
    axes[1].set_title(
        f"Sau xử lý Missing (toàn chuỗi 1949–1960): Đã điền đủ {sim_missing_count} điểm (4 điểm lẻ + 3 tháng 1953-08→10)",
        fontweight="bold",
    )
    axes[1].set_ylabel("Số hành khách")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", ncol=2, fontsize=9)

    zoom = slice("1952-11-01", "1954-06-01")
    axes[2].plot(series.loc[zoom].index, series.loc[zoom].values, color="#222222", linestyle="--", marker="o", markersize=4, label="Giá trị thật")
    axes[2].plot(s_ffill.loc[zoom].index, s_ffill.loc[zoom].values, color="#ff7f0e", linewidth=2, marker="s", markersize=4, label=f"Forward-fill (MAE={ffill_mae:.2f})")
    axes[2].plot(s_interp.loc[zoom].index, s_interp.loc[zoom].values, color="#2ca02c", linewidth=2, marker="^", markersize=4, label=f"Interpolation (MAE={interp_mae:.2f})")
    axes[2].set_title("Phóng to sau xử lý Missing (đoạn thiếu 3 tháng liên tiếp 1953-08 → 1953-10)", fontweight="bold")
    axes[2].set_xlabel("Thời gian")
    axes[2].set_ylabel("Số hành khách")
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(missing_img, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # =====================================================
    # PHẦN B: Phát hiện & xử lý Outliers (Gốc + 2 spike * 1.6)
    # =====================================================
    raw_out = _detect_outliers(series, window=window)

    s_spike = series.copy()
    spike_dates = series.index[OUTLIER_POSITIONS]
    injected_spikes = []
    for dt in spike_dates:
        orig_val = float(series.loc[dt])
        spiked_val = round(orig_val * OUTLIER_FACTOR, 2)
        s_spike.loc[dt] = spiked_val
        injected_spikes.append({"date": dt.strftime("%Y-%m"), "actual": orig_val, "spiked": spiked_val})

    spike_out = _detect_outliers(s_spike, window=window)
    s_cleaned = s_spike.mask(spike_out["roll_mask"]).interpolate(method="time")

    cleaned_mae = float(np.mean(np.abs(series.loc[spike_dates] - s_cleaned.loc[spike_dates])))
    for item, dt in zip(injected_spikes, spike_dates):
        item["cleaned"] = round(float(s_cleaned.loc[dt]), 2)

    outlier_img = out_dir / "07_outliers_before_after.png"
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True)

    axes[0].plot(s_spike.index, s_spike.values, color="#1f77b4", linewidth=1.6, label="Chuỗi có 2 spike giả lập (×1.6)")
    axes[0].plot(spike_out["roll_mean"].index, spike_out["roll_mean"].values, color="#ff7f0e", linestyle="--", linewidth=1.4, label=f"Rolling mean (w={window})")
    axes[0].fill_between(
        s_spike.index,
        spike_out["roll_lower"].values,
        spike_out["roll_upper"].values,
        color="#ff7f0e",
        alpha=0.16,
        label="Ngưỡng Rolling mean ± 3·std",
    )
    det_idx = s_spike.index[spike_out["roll_mask"]]
    axes[0].scatter(det_idx, s_spike.loc[det_idx].values, color="#d62728", s=70, zorder=5, label=f"Outlier phát hiện ({len(det_idx)} điểm)")
    axes[0].set_title(f"Trước xử lý Outliers: Phát hiện bằng Rolling mean/std (window = {window})", fontweight="bold")
    axes[0].set_ylabel("Số hành khách")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left")

    axes[1].plot(series.index, series.values, color="#555555", linestyle="--", linewidth=1.3, label="Chuỗi gốc ban đầu")
    axes[1].plot(s_cleaned.index, s_cleaned.values, color="#2ca02c", linewidth=1.8, label="Sau xử lý (nội suy thời gian)")
    axes[1].scatter(det_idx, s_cleaned.loc[det_idx].values, color="#2ca02c", edgecolor="#111111", s=60, zorder=5, label="Điểm đã khôi phục")
    axes[1].set_title("Sau xử lý Outliers: Loại bỏ gai nhọn và khôi phục mạch chuỗi", fontweight="bold")
    axes[1].set_xlabel("Thời gian (Năm)")
    axes[1].set_ylabel("Số hành khách")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(outlier_img, dpi=150, bbox_inches="tight")
    plt.close(fig)

    result = {
        "window": window,
        "missing": {
            "raw_missing_count": raw_missing_count,
            "simulated_missing_count": sim_missing_count,
            "dates": [d.strftime("%Y-%m") for d in missing_dates],
            "ffill_mae": round(ffill_mae, 2),
            "ffill_rmse": round(ffill_rmse, 2),
            "interp_mae": round(interp_mae, 2),
            "interp_rmse": round(interp_rmse, 2),
            "comparison_rows": missing_rows,
        },
        "outliers_raw": {
            "z_count": len(raw_out["z_dates"]),
            "z_dates": raw_out["z_dates"],
            "z_max_abs": raw_out["z_max_abs"],
            "iqr_count": len(raw_out["iqr_dates"]),
            "iqr_dates": raw_out["iqr_dates"],
            "iqr_bounds": raw_out["iqr_bounds"],
            "roll_count": len(raw_out["roll_dates"]),
            "roll_dates": raw_out["roll_dates"],
        },
        "outliers_simulated": {
            "factor": OUTLIER_FACTOR,
            "injected": injected_spikes,
            "z_dates": spike_out["z_dates"],
            "iqr_dates": spike_out["iqr_dates"],
            "roll_dates": spike_out["roll_dates"],
            "cleaned_mae": round(cleaned_mae, 2),
        },
        "images": {
            "missing_handling": str(missing_img),
            "outliers_before_after": str(outlier_img),
        },
    }

    if logger is not None:
        logger.info("Bài 4 hoàn thành: đã xuất 2 biểu đồ vào %s", out_dir)

    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    res = run()
    m = res["missing"]
    o_raw = res["outliers_raw"]
    o_sim = res["outliers_simulated"]

    print("=" * 65)
    print("BÀI TẬP 4: KIỂM TRA VÀ XỬ LÝ CHẤT LƯỢNG DỮ LIỆU")
    print("=" * 65)
    print(f"1. Missing gốc isna().sum() = {m['raw_missing_count']} | giả lập = {m['simulated_missing_count']} điểm ({m['dates']})")
    print(f"   - Forward-fill  : MAE = {m['ffill_mae']:.2f} | RMSE = {m['ffill_rmse']:.2f}")
    print(f"   - Interpolation : MAE = {m['interp_mae']:.2f} | RMSE = {m['interp_rmse']:.2f}")
    print(
        f"2. Outliers dữ liệu gốc: Z-score(|z|>3) = {o_raw['z_count']} (max|z|={o_raw['z_max_abs']}) | "
        f"IQR = {o_raw['iqr_count']} (bounds={o_raw['iqr_bounds']}) | Rolling(w={res['window']}) = {o_raw['roll_count']}"
    )
    print(f"3. Outliers giả lập (×{o_sim['factor']}): {o_sim['injected']}")
    print(f"   - Phát hiện: Z-score = {o_sim['z_dates']} | IQR = {o_sim['iqr_dates']} | Rolling = {o_sim['roll_dates']}")
    print(f"   - Sai số khôi phục sau nội suy: MAE = {o_sim['cleaned_mae']:.2f}")
    print(f"\nĐã lưu: {res['images']['missing_handling']}")
    print(f"Đã lưu: {res['images']['outliers_before_after']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
