"""Lab 2 – Bài 2: Kiểm định ADF trên chuỗi gốc a10."""

from pathlib import Path

import pandas as pd
from statsmodels.tsa.stattools import adfuller


ALPHA = 0.05


def main() -> None:
    """Đọc chuỗi doanh số gốc, chạy ADF và in kết quả cùng diễn giải."""
    # Tìm dữ liệu tương đối với vị trí script để chạy được từ mọi thư mục hiện hành.
    lab2_dir = Path(__file__).resolve().parents[1]
    data_path = lab2_dir / "data" / "raw" / "a10.csv"

    # Dùng dữ liệu gốc ở cột value; không sai phân trước khi kiểm định.
    data = pd.read_csv(data_path, parse_dates=["date"])
    series = data.set_index("date")["value"].dropna()

    # regression='c': có hằng số; autolag='AIC': tự chọn độ trễ theo AIC.
    result = adfuller(series, regression="c", autolag="AIC")
    adf_statistic, p_value, used_lag, n_observations, critical_values = result[:5]

    print("Lab 2 – Bài 2: Kiểm định ADF trên chuỗi gốc")
    print(f"Dataset: {data_path}")
    print(f"Chuỗi kiểm định: value (theo date), chưa sai phân")
    print(f"Số quan sát dùng trong hồi quy ADF: {n_observations}")
    print(f"Số lag sử dụng: {used_lag}")
    print(f"ADF Statistic: {adf_statistic:.6f}")
    print(f"p-value: {p_value:.6g}")
    print("Critical Values:")
    for level in ("1%", "5%", "10%"):
        print(f"  {level}: {critical_values[level]:.6f}")

    print("\nTrả lời câu hỏi:")
    print("1. H₀ của ADF: chuỗi có nghiệm đơn vị, tức là không dừng.")
    print(
        "2. p-value cho biết mức độ tương thích của dữ liệu với H₀; "
        "p-value nhỏ hơn hoặc bằng α là bằng chứng để bác bỏ H₀."
    )
    if p_value <= ALPHA:
        print(
            f"3. Với α = {ALPHA:.2f}, p-value ≤ α nên bác bỏ H₀. "
            "Kết luận: chuỗi dừng."
        )
    else:
        print(
            f"3. Với α = {ALPHA:.2f}, p-value > α nên chưa đủ bằng chứng bác bỏ H₀. "
            "Kết luận: chuỗi không dừng."
        )


    critical_value_5 = critical_values["5%"]
    print("\nĐối chiếu bổ sung với Critical Value (5%)")
    if adf_statistic <= critical_value_5:
        print(
            f"ADF Statistic ({adf_statistic:.6f}) ≤ Critical Value (5%) "
            f"({critical_value_5:.6f}), nên bác bỏ H₀; chuỗi dừng."
        )
    else:
        print(
            f"ADF Statistic ({adf_statistic:.6f}) > Critical Value (5%) "
            f"({critical_value_5:.6f}), nên chưa đủ cơ sở bác bỏ H₀; "
            "chuỗi không dừng."
        )

if __name__ == "__main__":
    main()
