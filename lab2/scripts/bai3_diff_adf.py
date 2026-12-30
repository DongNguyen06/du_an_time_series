"""Lab 2 – Bài 3: Sai phân bậc 1 và kiểm định ADF lần 2 trên a10.csv."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")  # Không hiển thị đồ thị ra màn hình, chỉ lưu ra file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

LAB2_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = LAB2_DIR / "data" / "raw" / "a10.csv"
IMAGES_DIR = LAB2_DIR / "docs" / "images"
ALPHA = 0.05

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_series(path: Path = DATA_PATH) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return pd.to_numeric(df["value"], errors="raise").dropna().sort_index()


def _adf_dict(series: pd.Series, alpha: float = ALPHA) -> dict:
    stat, pvalue, used_lag, nobs, crit = adfuller(
        series.dropna(), regression="c", autolag="AIC", result_object=False
    )[:5]
    return {
        "adf_stat": round(float(stat), 4),
        "p_value": float(pvalue),
        "used_lag": int(used_lag),
        "nobs": int(nobs),
        "crit_5": round(float(crit["5%"]), 4),
        "is_stationary": bool(pvalue <= alpha),
    }


def plot_diff(
    diff1: pd.Series,
    log_diff1: pd.Series,
    adf_diff1: dict,
    adf_log_diff1: dict,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True)

    axes[0].plot(diff1.index, diff1.values, color="#ff7f0e", linewidth=1.4, label="Sai phân bậc 1: y.diff(1)")
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_title(
        f"a10 sau sai phân bậc 1 — y.diff(1) "
        f"(ADF = {adf_diff1['adf_stat']:.4f}, p = {adf_diff1['p_value']:.4g} → Chưa dừng ở 5%)",
        fontweight="bold",
    )
    axes[0].set_ylabel("Δy_t")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(log_diff1.index, log_diff1.values, color="#2ca02c", linewidth=1.4, label="Log + sai phân bậc 1: log(y).diff(1)")
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_title(
        f"a10 sau log + sai phân bậc 1 — log(y).diff(1) "
        f"(ADF = {adf_log_diff1['adf_stat']:.4f}, p = {adf_log_diff1['p_value']:.4g} → Đã dừng, chọn d = 1)",
        fontweight="bold",
    )
    axes[1].set_xlabel("Thời gian")
    axes[1].set_ylabel("Δlog(y_t)")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(
    data_path: Path = DATA_PATH,
    images_dir: Path = IMAGES_DIR,
    alpha: float = ALPHA,
    logger=None,
) -> dict:
    """Thực hiện sai phân bậc 1, kiểm định ADF lần 2, xuất 02_a10_diff1.png và trả về dict."""
    y = load_series(Path(data_path))
    y_log = np.log(y)
    diff1 = y.diff(1).dropna()
    log_diff1 = y_log.diff(1).dropna()

    adf_raw = _adf_dict(y, alpha)
    adf_diff1 = _adf_dict(diff1, alpha)
    adf_log_diff1 = _adf_dict(log_diff1, alpha)

    img_path = Path(images_dir) / "02_a10_diff1.png"
    plot_diff(diff1, log_diff1, adf_diff1, adf_log_diff1, img_path)

    if adf_raw["is_stationary"]:
        selected_d = 0
        series_used = "y"
        verdict = f"Chuỗi gốc đã dừng theo ADF (p = {adf_raw['p_value']:.4g}). Chọn d = 0."
    elif adf_diff1["is_stationary"]:
        selected_d = 1
        series_used = "y"
        verdict = f"Sau sai phân bậc 1 trên y gốc, chuỗi dừng theo ADF (p = {adf_diff1['p_value']:.4g}). Chọn d = 1."
    elif adf_log_diff1["is_stationary"]:
        selected_d = 1
        series_used = "log(y)"
        verdict = (
            f"Sai phân bậc 1 trên y gốc chưa đạt tính dừng ở 5% (p = {adf_diff1['p_value']:.4g}) "
            f"do phương sai phình mạnh theo thời gian; sau khi biến đổi log(y) và lấy sai phân bậc 1 "
            f"chuỗi đạt tính dừng rõ rệt (ADF = {adf_log_diff1['adf_stat']:.4f}, p = {adf_log_diff1['p_value']:.4g}). "
            "Chọn d = 1 trên chuỗi log(y) (lưu ý còn mùa vụ 12 tháng)."
        )
    else:
        adf_diff2 = _adf_dict(y.diff(1).diff(1).dropna(), alpha)
        selected_d = 2 if adf_diff2["is_stationary"] else None
        series_used = "y"
        verdict = (
            f"Chuỗi dừng sau sai phân bậc 2 (p = {adf_diff2['p_value']:.4g}). Chọn d = 2."
            if selected_d == 2
            else "Chưa đạt tính dừng sau các phép sai phân thử nghiệm."
        )

    result = {
        "alpha": float(alpha),
        "n_diff1": int(len(diff1)),
        "adf_raw": adf_raw,
        "adf_diff1": adf_diff1,
        "adf_log_diff1": adf_log_diff1,
        "selected_d": selected_d,
        "series_used": series_used,
        "is_stationary_after_diff": bool(selected_d is not None),
        "answers": {
            "stationary_after_diff": verdict,
            "selected_d_text": f"Giá trị d trong ARIMA là d = {selected_d} (áp dụng trên chuỗi {series_used}).",
        },
        "images": {"diff1": str(img_path)},
    }

    if logger is not None:
        logger.info(
            "Bài 3 Sai phân & ADF hoàn thành: diff1 p=%.4g | log_diff1 ADF=%.4f p=%.4g -> chọn d=%s (%s)",
            adf_diff1["p_value"],
            adf_log_diff1["adf_stat"],
            adf_log_diff1["p_value"],
            selected_d,
            series_used,
        )

    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    res = run()
    print("=== LAB 2 – BÀI 3: SAI PHÂN BẬC 1 & KIỂM ĐỊNH ADF LẦN 2 ===")
    print(f"Đã lưu đồ thị: {res['images']['diff1']}")
    print(f"\n--- ADF chuỗi gốc          : stat = {res['adf_raw']['adf_stat']:.4f}, p = {res['adf_raw']['p_value']:.6g}")
    print(f"--- ADF sau y.diff(1)      : stat = {res['adf_diff1']['adf_stat']:.4f}, p = {res['adf_diff1']['p_value']:.6g}")
    print(f"--- ADF sau log(y).diff(1) : stat = {res['adf_log_diff1']['adf_stat']:.4f}, p = {res['adf_log_diff1']['p_value']:.6g}")
    print("\n--- Kết luận Bài 3 ---")
    print("1.", res["answers"]["stationary_after_diff"])
    print("2.", res["answers"]["selected_d_text"])


if __name__ == "__main__":
    main()
