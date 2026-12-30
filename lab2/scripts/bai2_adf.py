"""Lab 2 – Bài 2: Kiểm định ADF trên chuỗi gốc a10."""

from pathlib import Path
import sys

import pandas as pd
from statsmodels.tsa.stattools import adfuller

LAB2_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = LAB2_DIR / "data" / "raw" / "a10.csv"
ALPHA = 0.05


def run(data_path: Path = DATA_PATH, alpha: float = ALPHA, logger=None) -> dict:
    """Đọc chuỗi doanh số gốc a10.csv, chạy kiểm định ADF và trả về dict kết quả."""
    csv_path = Path(data_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {csv_path}")

    # Dùng dữ liệu gốc ở cột value; không sai phân trước khi kiểm định.
    data = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date")
    series = pd.to_numeric(data.set_index("date")["value"], errors="raise").dropna()

    # regression='c': có hằng số; autolag='AIC': tự chọn độ trễ theo AIC.
    adf_statistic, p_value, used_lag, n_observations, critical_values = adfuller(
        series, regression="c", autolag="AIC", result_object=False
    )[:5]

    is_stationary = bool(p_value <= alpha)
    crit_5 = float(critical_values["5%"])

    answers = {
        "h0": "H₀ của ADF: chuỗi có nghiệm đơn vị (unit root), tức là chuỗi không dừng.",
        "p_value_meaning": (
            "p-value cho biết mức độ tương thích của dữ liệu với H₀; "
            f"nếu p-value ≤ α ({alpha:.2f}) thì bác bỏ H₀ và kết luận chuỗi dừng."
        ),
        "conclusion": (
            f"Với α = {alpha:.2f}, p-value ({p_value:.6g}) ≤ α nên bác bỏ H₀ → chuỗi dừng."
            if is_stationary
            else f"Với α = {alpha:.2f}, p-value ({p_value:.6g}) > α và ADF ({adf_statistic:.4f}) > "
            f"Critical Value 5% ({crit_5:.4f}) nên chưa đủ bằng chứng bác bỏ H₀ → chuỗi KHÔNG dừng."
        ),
    }

    result = {
        "dataset": csv_path.name,
        "alpha": float(alpha),
        "n_obs_series": int(len(series)),
        "n_obs_adf": int(n_observations),
        "used_lag": int(used_lag),
        "adf_stat": round(float(adf_statistic), 6),
        "p_value": float(p_value),
        "critical_values": {k: round(float(critical_values[k]), 6) for k in ("1%", "5%", "10%")},
        "is_stationary": is_stationary,
        "verdict": "Dừng" if is_stationary else "Không dừng",
        "answers": answers,
    }

    if logger is not None:
        logger.info(
            "Bài 2 ADF hoàn thành: ADF=%.4f, p=%.6g, crit(5%%)=%.4f -> %s",
            result["adf_stat"],
            result["p_value"],
            result["critical_values"]["5%"],
            result["verdict"],
        )

    return result


def main() -> None:
    """Chạy kiểm định ADF và in kết quả cùng diễn giải."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    res = run()
    crit = res["critical_values"]
    crit_5 = crit["5%"]

    print("Lab 2 – Bài 2: Kiểm định ADF trên chuỗi gốc")
    print(f"Dataset: {DATA_PATH}")
    print("Chuỗi kiểm định: value (theo date), chưa sai phân")
    print(f"Số quan sát dùng trong hồi quy ADF: {res['n_obs_adf']}")
    print(f"Số lag sử dụng: {res['used_lag']}")
    print(f"ADF Statistic: {res['adf_stat']:.6f}")
    print(f"p-value: {res['p_value']:.6g}")
    print("Critical Values:")
    for level in ("1%", "5%", "10%"):
        print(f"  {level}: {crit[level]:.6f}")

    print("\nTrả lời câu hỏi:")
    print(f"1. {res['answers']['h0']}")
    print(f"2. {res['answers']['p_value_meaning']}")
    print(f"3. {res['answers']['conclusion']}")

    print("\nĐối chiếu bổ sung với Critical Value (5%)")
    if res["adf_stat"] <= crit_5:
        print(
            f"ADF Statistic ({res['adf_stat']:.6f}) ≤ Critical Value (5%) "
            f"({crit_5:.6f}), nên bác bỏ H₀; chuỗi dừng."
        )
    else:
        print(
            f"ADF Statistic ({res['adf_stat']:.6f}) > Critical Value (5%) "
            f"({crit_5:.6f}), nên chưa đủ cơ sở bác bỏ H₀; chuỗi không dừng."
        )


if __name__ == "__main__":
    main()
