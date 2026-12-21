from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


N_LAGS = 40


def main() -> None:
    lab1_dir = Path(__file__).resolve().parents[1]
    csv_path = lab1_dir / "data" / "raw" / "AirPassengers.csv"
    images_dir = lab1_dir / "docs" / "images"

    if not csv_path.is_file():
        raise FileNotFoundError(f"AirPassengers data file not found: {csv_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image output directory not found: {images_dir}")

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
    series = data.set_index("Month")["#Passengers"]

    if series.isna().any():
        raise ValueError("#Passengers contains missing values; no rows were dropped or filled.")
    if len(series) <= N_LAGS:
        raise ValueError(
            f"ACF/PACF with {N_LAGS} lags requires more than {N_LAGS} observations; "
            f"found {len(series)}."
        )

    print("AirPassengers data preview:")
    print(data.head())
    data.set_index("Month").info()

    raw_series_path = images_dir / "01_raw_series.png"
    acf_pacf_path = images_dir / "02_acf_pacf.png"

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(series.index, series.values, color="tab:blue", linewidth=1.5)
    ax.set_title("AirPassengers - raw series")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (thousands)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(raw_series_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, (acf_ax, pacf_ax) = plt.subplots(1, 2, figsize=(14, 5))
    plot_acf(series, lags=N_LAGS, ax=acf_ax, title="ACF - 40 lags")
    plot_pacf(series, lags=N_LAGS, ax=pacf_ax, method="ywm", title="PACF - 40 lags")
    fig.tight_layout()
    fig.savefig(acf_pacf_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved raw series plot: {raw_series_path}")
    print(f"Saved ACF/PACF plot: {acf_pacf_path}")


if __name__ == "__main__":
    main()
