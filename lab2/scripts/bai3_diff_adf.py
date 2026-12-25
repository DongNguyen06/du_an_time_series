''' Bài 3: Sai phân bậc 1 và kiểm định ADF lần 2'''
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Không hiển thị đồ thị ra màn hình, chỉ lưu ra file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

LAB2_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = LAB2_DIR / "data" / "raw" / "a10.csv"
IMG_PATH = LAB2_DIR / "docs" / "images" / "bai3_diff_adf.png"
ALPHA = 0.05


def load_series(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df["value"].dropna().sort_index()


def plot_diff(diff1: pd.Series, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(diff1, label="Sai phân bậc 1")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("a10 sau sai phân bậc 1")
    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Chênh lệch so với tháng trước")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_adf(series: pd.Series) -> float:
    stat, pvalue = adfuller(series, regression="c", autolag="AIC")[:2]
    print(f"ADF statistic: {stat:.4f}")
    print(f"p-value: {pvalue:.6g}")
    return pvalue


def main() -> None:
    y = load_series(DATA_PATH)
    y_log = np.log(y)
    diff1 = y.diff(1).dropna()
    plot_diff(diff1, IMG_PATH)
    print(f"Đã lưu đồ thị: {IMG_PATH}")

    print("\n--- ADF chuỗi gốc ---")
    p_goc = run_adf(y)
    print("\n--- ADF sau sai phân bậc 1 ---")
    p_diff = run_adf(diff1)
    print("\n--- ADF sau log + sai phân bậc 1 ---")
    p_log = run_adf(y_log.diff(1).dropna())

    print("\n--- Kết luận Bài 3 ---")
    if p_goc <= ALPHA:
        print(f"Chuỗi gốc dừng theo ADF (p = {p_goc:.4g}). Chọn d = 0.")
    elif p_diff <= ALPHA:
        print(f"Sau sai phân bậc 1, chuỗi dừng theo ADF (p = {p_diff:.4g}).")
        print("Chọn d = 1.")
    elif p_log <= ALPHA:
        print(f"Sai phân bậc 1 trên y chưa đạt tính dừng (p = {p_diff:.4g}).")
        print(f"Log rồi sai phân bậc 1 đạt tính dừng theo ADF (p = {p_log:.4g}).")
        print("Chọn d = 1, mô hình ARIMA dùng chuỗi log(y).")
        print("Thành phần mùa vụ 12 tháng được xử lý bằng SARIMA (s = 12).")
    else:
        print("\n--- ADF sau sai phân bậc 2 ---")
        p_d2 = run_adf(y.diff(1).diff(1).dropna())
        if p_d2 <= ALPHA:
            print(f"Chuỗi dừng theo ADF sau 2 lần sai phân (p = {p_d2:.4g}).")
            print("Chọn d = 2.")
        else:
            print("Không phương án nào đạt tính dừng theo ADF, không chọn được d.")


if __name__ == "__main__":
    main()