"""Bài tập 2 (Chương 2): Kiểm tra White Noise và so sánh ACF với chuỗi AirPassengers
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

LAB1_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = LAB1_DIR / "data" / "raw" / "AirPassengers.csv"
IMAGES_DIR = LAB1_DIR / "docs" / "images"
N_POINTS = 1000
N_LAGS = 40
SEED = 42

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_air_passengers(data_path: Path = DATA_PATH) -> pd.Series:
    """Đọc AirPassengers.csv thành Series có DatetimeIndex theo tháng."""
    csv_path = Path(data_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"AirPassengers data file not found: {csv_path}")

    data = pd.read_csv(csv_path)
    missing_columns = {"Month", "#Passengers"}.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing_columns))}")

    data["Month"] = pd.to_datetime(data["Month"], format="%Y-%m", errors="raise")
    data = data.sort_values("Month").set_index("Month")
    series = pd.to_numeric(data["#Passengers"], errors="raise").astype(float)
    series.index.freq = "MS"  # dữ liệu theo tháng (Month Start)
    if series.isna().any():
        raise ValueError("#Passengers contains missing values.")
    return series


def generate_white_noise(n: int = N_POINTS, seed: int = SEED) -> np.ndarray:
    """Sinh n điểm white noise Gaussian N(0, 1) với seed cố định để tái lập kết quả."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=1.0, size=n)


def acf_summary(values, lags: int) -> dict:
    """Tính ACF kèm dải tin cậy 95% và đếm số lag (1..lags) vượt ngưỡng.

    Dùng ngưỡng xấp xỉ ±1.96/sqrt(N) (giả định white noise) – đúng với đường
    nét đứt chuẩn khi kiểm định "chuỗi có phải white noise không".
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    acf_vals = acf(arr, nlags=lags, fft=True)
    bound = 1.96 / np.sqrt(n)
    sig_lags = [int(k) for k in range(1, lags + 1) if abs(acf_vals[k]) > bound]
    lb = acorr_ljungbox(arr, lags=[10, 20, lags], return_df=True)
    return {
        "n": n,
        "acf": acf_vals,
        "bound": float(bound),
        "sig_lags": sig_lags,
        "sig_count": len(sig_lags),
        "sig_ratio": len(sig_lags) / lags,
        "max_abs_acf": float(np.max(np.abs(acf_vals[1:]))),
        "max_abs_lag": int(np.argmax(np.abs(acf_vals[1:])) + 1),
        "mean_abs_acf": float(np.mean(np.abs(acf_vals[1:]))),
        "ljung_box": {
            int(lag): {"stat": round(float(row.lb_stat), 3), "p_value": float(row.lb_pvalue)}
            for lag, row in lb.iterrows()
        },
    }


def run(
    data_path: Path = DATA_PATH,
    images_dir: Path = IMAGES_DIR,
    n_points: int = N_POINTS,
    lags: int = N_LAGS,
    seed: int = SEED,
    logger=None,
) -> dict:
    """Thực hiện Bài 2 và trả về dict kết quả (số liệu + kết luận + đường dẫn ảnh)."""
    out_dir = Path(images_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sinh white noise 1000 điểm & đọc AirPassengers
    wn = generate_white_noise(n_points, seed)
    ap = load_air_passengers(data_path)
    if len(ap) <= lags:
        raise ValueError(f"ACF with {lags} lags requires more than {lags} observations; found {len(ap)}.")

    # 2. ACF + kiểm tra ngưỡng tin cậy 95%
    wn_res = acf_summary(wn, lags)
    ap_res = acf_summary(ap.values, lags)
    expected_false = 0.05 * lags  # số lag "vượt ngưỡng do ngẫu nhiên" kỳ vọng với mức 5%

    # 3. Vẽ đối chiếu: hàng trên = chuỗi, hàng dưới = ACF
    fig_path = out_dir / "03_white_noise_vs_ap.png"
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    ax = axes[0, 0]
    ax.plot(np.arange(n_points), wn, color="#7f7f7f", linewidth=0.7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"White Noise N(0,1) – {n_points} điểm (seed={seed})", fontweight="bold")
    ax.set_xlabel("Thời điểm t")
    ax.set_ylabel("Giá trị")
    ax.grid(True, linestyle="--", alpha=0.35)

    ax = axes[0, 1]
    ax.plot(ap.index, ap.values, color="#1f77b4", linewidth=1.5)
    ax.set_title("AirPassengers (1949–1960)", fontweight="bold")
    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Số hành khách (nghìn người)")
    ax.grid(True, linestyle="--", alpha=0.35)

    for ax, values, res, name in (
        (axes[1, 0], wn, wn_res, "White Noise"),
        (axes[1, 1], ap.values, ap_res, "AirPassengers"),
    ):
        plot_acf(values, lags=lags, ax=ax, alpha=0.05, bartlett_confint=False,
                 title=f"ACF {name} ({lags} lags, CI 95%)")
        ax.axhline(res["bound"], color="red", linestyle="--", linewidth=0.9)
        ax.axhline(-res["bound"], color="red", linestyle="--", linewidth=0.9,
                   label=f"±1.96/√N = ±{res['bound']:.3f}")
        ax.set_xlabel("Độ trễ (Lag)")
        ax.set_ylabel("ACF")
        ax.set_ylim(-1.05, 1.05)
        ax.legend(loc="upper right", fontsize=9)
        ax.text(0.02, 0.04, f"Lag vượt ngưỡng: {res['sig_count']}/{lags}",
                transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Bài 2: So sánh ACF của White Noise và AirPassengers", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Kết luận & 5 dòng mô tả sự khác nhau (sinh từ số liệu thực tế)
    wn_lb = wn_res["ljung_box"][lags]
    ap_lb = ap_res["ljung_box"][lags]
    wn_in_band = lags - wn_res["sig_count"]
    wn_sig_text = ", ".join(map(str, wn_res["sig_lags"])) or "không có"

    kiem_tra_wn = (
        f"White noise: {wn_in_band}/{lags} lag nằm trong ngưỡng 95% (±{wn_res['bound']:.4f}); "
        f"{wn_res['sig_count']} lag vượt ngưỡng ({wn_sig_text}), phù hợp mức kỳ vọng ~{expected_false:.0f} lag "
        f"do ngẫu nhiên ở mức ý nghĩa 5%. Ljung-Box lag {lags}: p-value = {wn_lb['p_value']:.4f} "
        f"{'> 0.05 → không bác bỏ H0, chuỗi là white noise' if wn_lb['p_value'] > 0.05 else '≤ 0.05 → có tự tương quan'}."
    )

    five_lines = [
        (
            f"Mức độ tự tương quan: ACF của white noise ≈ 0 ở mọi lag (|ACF| lớn nhất = "
            f"{wn_res['max_abs_acf']:.4f} tại lag {wn_res['max_abs_lag']}), còn AirPassengers rất cao "
            f"(ACF(1) = {ap_res['acf'][1]:.4f}, |ACF| trung bình = {ap_res['mean_abs_acf']:.4f} so với "
            f"{wn_res['mean_abs_acf']:.4f})."
        ),
        (
            f"Ngưỡng tin cậy 95%: white noise có {wn_res['sig_count']}/{lags} lag vượt ngưỡng (chỉ là dao động "
            f"ngẫu nhiên), trong khi AirPassengers có {ap_res['sig_count']}/{lags} lag vượt ngưỡng "
            f"±{ap_res['bound']:.4f}."
        ),
        (
            f"Hình dạng ACF: white noise dao động ngẫu nhiên quanh 0, không có cấu trúc; AirPassengers giảm "
            f"chậm và kéo dài từ {ap_res['acf'][1]:.2f} xuống {ap_res['acf'][lags]:.2f} ở lag {lags} → "
            f"dấu hiệu xu hướng (trend), chuỗi không dừng."
        ),
        (
            f"Tính mùa vụ: white noise không có đỉnh lặp lại, còn ACF của AirPassengers có các đỉnh cục bộ tại "
            f"lag 12 ({ap_res['acf'][12]:.4f}), 24 ({ap_res['acf'][24]:.4f}), 36 ({ap_res['acf'][36]:.4f}) "
            f"→ chu kỳ mùa vụ 12 tháng."
        ),
        (
            f"Khả năng dự báo: Ljung-Box (lag {lags}) cho white noise p = {wn_lb['p_value']:.4f} (không thể dự báo "
            f"từ quá khứ), còn AirPassengers p < 0.0001 (Q = {ap_lb['stat']:.1f}) → "
            f"chuỗi có quy luật, quá khứ chứa thông tin hữu ích để dự báo."
        ),
    ]

    key_lags = [1, 2, 3, 6, 12, 24, 36]
    result = {
        "seed": seed,
        "n_points": n_points,
        "lags": lags,
        "white_noise": {
            "mean": round(float(wn.mean()), 4),
            "std": round(float(wn.std(ddof=1)), 4),
            "min": round(float(wn.min()), 4),
            "max": round(float(wn.max()), 4),
            "ci_bound": round(wn_res["bound"], 4),
            "sig_count": wn_res["sig_count"],
            "sig_lags": wn_res["sig_lags"],
            "in_band_count": wn_in_band,
            "max_abs_acf": round(wn_res["max_abs_acf"], 4),
            "max_abs_lag": wn_res["max_abs_lag"],
            "acf_key": {str(k): round(float(wn_res["acf"][k]), 4) for k in key_lags if k <= lags},
            "ljung_box": wn_res["ljung_box"],
        },
        "air_passengers": {
            "n": ap_res["n"],
            "ci_bound": round(ap_res["bound"], 4),
            "sig_count": ap_res["sig_count"],
            "sig_lags": ap_res["sig_lags"],
            "acf_key": {str(k): round(float(ap_res["acf"][k]), 4) for k in key_lags if k <= lags},
            "ljung_box": ap_res["ljung_box"],
        },
        "expected_false_positives": expected_false,
        "conclusion": {
            "kiem_tra_white_noise": kiem_tra_wn,
            "five_lines": five_lines,
        },
        "images": {"white_noise_vs_ap": str(fig_path)},
    }

    if logger is not None:
        logger.info("Bài 2 hoàn thành: đã xuất 1 biểu đồ vào %s", out_dir)

    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    res = run()
    wn = res["white_noise"]
    ap = res["air_passengers"]
    c = res["conclusion"]

    print("=" * 65)
    print("BÀI TẬP 2: KIỂM TRA WHITE NOISE")
    print("=" * 65)
    print(
        f"White noise: n={res['n_points']}, seed={res['seed']} | mean={wn['mean']} | std={wn['std']} | "
        f"min={wn['min']} | max={wn['max']}"
    )
    print(f"ACF white noise tiêu biểu  : {wn['acf_key']}")
    print(f"ACF AirPassengers tiêu biểu: {ap['acf_key']}")
    print(
        f"Lag vượt ngưỡng 95%: White noise {wn['sig_count']}/{res['lags']} (±{wn['ci_bound']}) | "
        f"AirPassengers {ap['sig_count']}/{res['lags']} (±{ap['ci_bound']})"
    )
    print("\n=== KIỂM TRA NGƯỠNG TIN CẬY 95% ===")
    print(c["kiem_tra_white_noise"])
    print("\n=== 5 DÒNG MÔ TẢ SỰ KHÁC NHAU ===")
    for i, line in enumerate(c["five_lines"], start=1):
        print(f"{i}. {line}")
    print(f"\nĐã lưu: {res['images']['white_noise_vs_ap']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
