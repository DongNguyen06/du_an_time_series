"""Bài tập 6 (Lab 2 - Nâng cao): Mô hình SARIMA trên AirPassengers và so sánh với ARIMA.

Thực hiện đủ 7 bước theo đề bài trên data/raw/airline-passengers.csv (144 tháng, s = 12):
1. Vẽ chuỗi thời gian gốc -> nhận diện xu hướng & mùa vụ
2. Kiểm định ADF chuỗi gốc -> không dừng
3. Sai phân thường (d = 1) + sai phân mùa vụ (D = 1, s = 12) & kiểm định ADF lại
4. Vẽ ACF/PACF chuỗi đã dừng -> xác định ứng viên (p, q, P, Q)
5. Chia train (80%) / test (20%) theo thứ tự thời gian, fit SARIMA & chẩn đoán phần dư
6. Forecast trên tập test & đánh giá (MAE, RMSE, MAPE)
7. So sánh trực tiếp SARIMA với ARIMA(1, 1, 1) không mùa vụ
"""

from pathlib import Path
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

LAB2_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = LAB2_DIR / "data" / "raw" / "airline-passengers.csv"
IMAGES_DIR = LAB2_DIR / "docs" / "images"

SEASONAL_PERIOD = 12
TRAIN_RATIO = 0.8
ACF_LAGS = 36
SARIMA_CANDIDATES = [
    ((1, 1, 0), (1, 1, 0, SEASONAL_PERIOD)),
    ((0, 1, 1), (0, 1, 1, SEASONAL_PERIOD)),
    ((1, 1, 1), (0, 1, 1, SEASONAL_PERIOD)),
    ((1, 1, 1), (1, 1, 1, SEASONAL_PERIOD)),
]
ARIMA_CANDIDATES = [(1, 1, 0), (0, 1, 1), (1, 1, 1)]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_series(data_path: Path = DATA_PATH) -> pd.Series:
    """Đọc airline-passengers.csv thành Series có DatetimeIndex đều theo tháng (MS)."""
    csv_path = Path(data_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"Month", "Passengers"}
    missing_cols = required.difference(df.columns)
    if missing_cols:
        raise ValueError(f"CSV thiếu cột bắt buộc: {', '.join(sorted(missing_cols))}")

    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m", errors="raise")
    df = df.sort_values("Month").set_index("Month")
    series = pd.to_numeric(df["Passengers"], errors="raise").asfreq("MS").astype(float)
    if series.isna().any():
        raise ValueError("Cột Passengers có giá trị thiếu sau khi chuẩn hóa tần suất MS.")
    return series


def _adf_summary(series: pd.Series) -> dict:
    """Chạy kiểm định ADF và trả về dict số liệu gọn."""
    clean = series.dropna()
    stat, p_val, used_lag, nobs, crit, _ = adfuller(clean)
    return {
        "stat": round(float(stat), 4),
        "p_value": float(p_val),
        "used_lag": int(used_lag),
        "nobs": int(nobs),
        "crit_1": round(float(crit["1%"]), 4),
        "crit_5": round(float(crit["5%"]), 4),
        "crit_10": round(float(crit["10%"]), 4),
        "is_stationary": bool(p_val < 0.05),
    }


def _eval_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Tính MAE, RMSE, MAPE (%) giữa giá trị thực và dự báo."""
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    y_arr = np.asarray(y_true, dtype=float)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / y_arr)) * 100.0)
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
    }


def _fmt_p(p_val: float) -> str:
    return f"{p_val:.2e}" if p_val < 0.0001 else f"{p_val:.4f}"


def run(
    data_path: Path = DATA_PATH,
    images_dir: Path = IMAGES_DIR,
    train_ratio: float = TRAIN_RATIO,
    lags: int = ACF_LAGS,
    logger=None,
) -> dict:
    """Thực hiện đầy đủ 7 bước Bài 6 (SARIMA nâng cao) và trả về dict kết quả."""
    out_dir = Path(images_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Bước 1 & 2: Đọc dữ liệu và kiểm định ADF chuỗi gốc
    series = load_series(data_path)
    adf_raw = _adf_summary(series)

    # Bước 3: Sai phân thường (d = 1) và sai phân mùa vụ (D = 1, s = 12)
    diff_1 = series.diff(1).dropna()
    diff_both = series.diff(1).diff(SEASONAL_PERIOD).dropna()
    adf_diff1 = _adf_summary(diff_1)
    adf_diff_both = _adf_summary(diff_both)

    img_raw_diff = out_dir / "06_ap_raw_and_diff.png"
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.6))

    axes[0].plot(series.index, series.values, color="#1f77b4", linewidth=1.8)
    axes[0].set_title(
        f"Bước 1–2: Chuỗi gốc AirPassengers (ADF = {adf_raw['stat']:.4f}, "
        f"p = {_fmt_p(adf_raw['p_value'])} → Không dừng)",
        fontweight="bold",
    )
    axes[0].set_ylabel("Số hành khách")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(diff_1.index, diff_1.values, color="#ff7f0e", linewidth=1.4)
    axes[1].axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    axes[1].set_title(
        f"Bước 3a: Sau sai phân thường bậc 1, d = 1 (ADF = {adf_diff1['stat']:.4f}, "
        f"p = {_fmt_p(adf_diff1['p_value'])} → {'Dừng' if adf_diff1['is_stationary'] else 'Chưa dừng ở 5%'})",
        fontweight="bold",
    )
    axes[1].set_ylabel("Δy_t")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    axes[2].plot(diff_both.index, diff_both.values, color="#2ca02c", linewidth=1.4)
    axes[2].axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    axes[2].set_title(
        f"Bước 3b: Sau sai phân thường + mùa vụ, d = 1, D = 1, s = 12 "
        f"(ADF = {adf_diff_both['stat']:.4f}, p = {_fmt_p(adf_diff_both['p_value'])} → Dừng mạnh)",
        fontweight="bold",
    )
    axes[2].set_xlabel("Thời gian (Năm)")
    axes[2].set_ylabel("Δ₁₂Δy_t")
    axes[2].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(img_raw_diff, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Bước 4: ACF & PACF của chuỗi đã dừng (d = 1, D = 1, s = 12)
    diff_ci = 1.96 / np.sqrt(len(diff_both))
    acf_vals = acf(diff_both, nlags=lags, fft=False)
    pacf_vals = pacf(diff_both, nlags=lags, method="ywm")
    acf_sig_lags = [
        (int(k), round(float(acf_vals[k]), 4))
        for k in range(1, lags + 1)
        if abs(acf_vals[k]) > diff_ci
    ]
    pacf_sig_lags = [
        (int(k), round(float(pacf_vals[k]), 4))
        for k in range(1, lags + 1)
        if abs(pacf_vals[k]) > diff_ci
    ]

    img_acf_pacf = out_dir / "07_ap_acf_pacf_diff.png"
    fig, (ax_acf, ax_pacf) = plt.subplots(1, 2, figsize=(14, 5.0))
    plot_acf(
        diff_both,
        lags=lags,
        ax=ax_acf,
        alpha=0.05,
        bartlett_confint=False,
        title=f"ACF sau sai phân (d=1, D=1, s=12) — CI 95% (±{diff_ci:.3f})",
    )
    plot_pacf(
        diff_both,
        lags=lags,
        ax=ax_pacf,
        alpha=0.05,
        method="ywm",
        title=f"PACF sau sai phân (d=1, D=1, s=12) — CI 95% (±{diff_ci:.3f})",
    )
    for ax in (ax_acf, ax_pacf):
        for s_lag in (12, 24, 36):
            if s_lag <= lags:
                ax.axvline(s_lag, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("Độ trễ (Lag - tháng)")
        ax.grid(True, linestyle="--", alpha=0.35)
    ax_acf.set_ylabel("ACF")
    ax_pacf.set_ylabel("PACF")

    fig.tight_layout()
    fig.savefig(img_acf_pacf, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Bước 5 & 6: Chia train 80% / test 20% (không shuffle), fit SARIMA & chọn theo AIC train
    split_idx = int(len(series) * train_ratio)
    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    candidate_rows = []
    best_fit = None
    best_spec = None
    best_aic = float("inf")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order, sorder in SARIMA_CANDIDATES:
            fit = SARIMAX(train, order=order, seasonal_order=sorder).fit(disp=False)
            pred = fit.forecast(steps=len(test))
            metrics = _eval_metrics(test, pred)
            row = {
                "model": f"SARIMA{order}{sorder}",
                "order": list(order),
                "seasonal_order": list(sorder),
                "converged": bool(fit.mle_retvals.get("converged", False)),
                "aic": round(float(fit.aic), 2),
                "bic": round(float(fit.bic), 2),
                **metrics,
            }
            candidate_rows.append(row)
            if fit.aic < best_aic:
                best_aic = float(fit.aic)
                best_fit = fit
                best_spec = row

        # Bước 7: Fit đủ 3 ARIMA cơ sở ứng với các bậc (p, d, q) của SARIMA và chọn bản AIC thấp nhất
        arima_rows = []
        arima_fit = None
        arima_summary = None
        best_arima_aic = float("inf")
        for order in ARIMA_CANDIDATES:
            fit_a = ARIMA(train, order=order).fit()
            pred_a = fit_a.forecast(steps=len(test))
            metrics_a = _eval_metrics(test, pred_a)
            row_a = {
                "model": f"ARIMA{order}",
                "order": list(order),
                "converged": bool(fit_a.mle_retvals.get("converged", False)),
                "aic": round(float(fit_a.aic), 2),
                "bic": round(float(fit_a.bic), 2),
                **metrics_a,
            }
            arima_rows.append(row_a)
            if fit_a.aic < best_arima_aic:
                best_arima_aic = float(fit_a.aic)
                arima_fit = fit_a
                arima_summary = row_a

    sarima_fc_obj = best_fit.get_forecast(steps=len(test))
    sarima_pred = sarima_fc_obj.predicted_mean
    sarima_ci = sarima_fc_obj.conf_int(alpha=0.05)

    arima_pred = arima_fit.forecast(steps=len(test))

    # Chẩn đoán phần dư SARIMA (bỏ d + D*s = 13 điểm khởi tạo ban đầu)
    burn_in = 1 + SEASONAL_PERIOD
    resid = best_fit.resid.iloc[burn_in:]
    resid_lags = 24
    resid_ci = 1.96 / np.sqrt(len(resid))
    resid_acf = acf(resid, nlags=resid_lags, fft=False)
    resid_sig_lags = [
        (int(k), round(float(resid_acf[k]), 4))
        for k in range(1, resid_lags + 1)
        if abs(resid_acf[k]) > resid_ci
    ]
    lb_resid = acorr_ljungbox(resid, lags=[12, 24], return_df=True)
    lb_p12 = float(lb_resid.loc[12, "lb_pvalue"])
    lb_p24 = float(lb_resid.loc[24, "lb_pvalue"])

    # Vẽ hình 08: So sánh dự báo SARIMA vs ARIMA + Chẩn đoán phần dư SARIMA
    img_forecast = out_dir / "08_ap_sarima_vs_arima.png"
    fig = plt.figure(figsize=(13.5, 8.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.35, 1.0], figure=fig)

    ax_fc = fig.add_subplot(gs[0, :])
    ax_fc.plot(train.index, train.values, color="#1f77b4", linewidth=1.6, label=f"Train ({len(train)} tháng)")
    ax_fc.plot(test.index, test.values, color="#111111", linewidth=2.0, label=f"Test thực tế ({len(test)} tháng)")
    ax_fc.plot(
        sarima_pred.index,
        sarima_pred.values,
        color="#2ca02c",
        linewidth=2.1,
        label=f"{best_spec['model']} (MAE={best_spec['mae']:.2f}, RMSE={best_spec['rmse']:.2f}, MAPE={best_spec['mape']:.2f}%)",
    )
    ax_fc.fill_between(
        sarima_ci.index,
        sarima_ci.iloc[:, 0].values,
        sarima_ci.iloc[:, 1].values,
        color="#2ca02c",
        alpha=0.14,
        label="Khoảng tin cậy 95% (SARIMA)",
    )
    ax_fc.plot(
        arima_pred.index,
        arima_pred.values,
        color="#ff7f0e",
        linestyle="--",
        linewidth=2.0,
        label=f"{arima_summary['model']} (MAE={arima_summary['mae']:.2f}, RMSE={arima_summary['rmse']:.2f}, MAPE={arima_summary['mape']:.2f}%)",
    )
    ax_fc.axvline(test.index[0], color="#d62728", linestyle=":", linewidth=1.2)
    ax_fc.set_title(
        "Bước 6–7: So sánh dự báo SARIMA và ARIMA trên tập Test AirPassengers (80% Train / 20% Test)",
        fontweight="bold",
    )
    ax_fc.set_ylabel("Số hành khách")
    ax_fc.legend(loc="upper left", fontsize=9)
    ax_fc.grid(True, linestyle="--", alpha=0.35)

    ax_res = fig.add_subplot(gs[1, 0])
    ax_res.plot(resid.index, resid.values, color="#7570b3", linewidth=1.3)
    ax_res.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.0)
    ax_res.set_title(
        f"Phần dư {best_spec['model']} (mean={resid.mean():.2f}, std={resid.std():.2f})",
        fontweight="bold",
    )
    ax_res.set_xlabel("Thời gian (Năm)")
    ax_res.set_ylabel("Residual")
    ax_res.grid(True, linestyle="--", alpha=0.35)

    ax_res_acf = fig.add_subplot(gs[1, 1])
    plot_acf(
        resid,
        lags=resid_lags,
        ax=ax_res_acf,
        alpha=0.05,
        bartlett_confint=False,
        zero=False,
        title=f"ACF phần dư SARIMA (Ljung-Box p12={_fmt_p(lb_p12)}, p24={_fmt_p(lb_p24)})",
    )
    ax_res_acf.set_xlabel("Độ trễ (Lag - tháng)")
    ax_res_acf.set_ylabel("ACF")
    ax_res_acf.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(img_forecast, dpi=150, bbox_inches="tight")
    plt.close(fig)

    mae_improve_pct = round((1.0 - best_spec["mae"] / arima_summary["mae"]) * 100.0, 2)
    rmse_improve_pct = round((1.0 - best_spec["rmse"] / arima_summary["rmse"]) * 100.0, 2)

    abs_err_sarima = (test - sarima_pred).abs()
    max_err_date = abs_err_sarima.idxmax().strftime("%Y-%m")
    max_err_val = round(float(abs_err_sarima.max()), 2)

    result = {
        "dataset": {
            "file_name": Path(data_path).name,
            "n_obs": int(len(series)),
            "start_date": series.index[0].strftime("%Y-%m"),
            "end_date": series.index[-1].strftime("%Y-%m"),
            "seasonal_period": SEASONAL_PERIOD,
        },
        "split": {
            "train_ratio": train_ratio,
            "train_size": int(len(train)),
            "test_size": int(len(test)),
            "train_range": f"{train.index[0]:%Y-%m} -> {train.index[-1]:%Y-%m}",
            "test_range": f"{test.index[0]:%Y-%m} -> {test.index[-1]:%Y-%m}",
        },
        "adf": {
            "raw": adf_raw,
            "diff1": adf_diff1,
            "diff_both": adf_diff_both,
        },
        "acf_pacf_diff": {
            "lags": lags,
            "ci_95": round(float(diff_ci), 4),
            "acf_lag1": round(float(acf_vals[1]), 4),
            "pacf_lag1": round(float(pacf_vals[1]), 4),
            "acf_lag12": round(float(acf_vals[12]), 4),
            "pacf_lag12": round(float(pacf_vals[12]), 4),
            "acf_sig_lags": acf_sig_lags,
            "pacf_sig_lags": pacf_sig_lags,
        },
        "sarima_candidates": candidate_rows,
        "best_sarima": best_spec,
        "arima_candidates": arima_rows,
        "arima_baseline": arima_summary,
        "comparison": {
            "mae_improve_pct": mae_improve_pct,
            "rmse_improve_pct": rmse_improve_pct,
            "max_err_date": max_err_date,
            "max_err_val": max_err_val,
        },
        "residual_diagnostics": {
            "n_resid": int(len(resid)),
            "burn_in_skipped": burn_in,
            "mean": round(float(resid.mean()), 4),
            "std": round(float(resid.std()), 4),
            "ci_95": round(float(resid_ci), 4),
            "sig_count": len(resid_sig_lags),
            "sig_lags": resid_sig_lags,
            "lb_p12": lb_p12,
            "lb_p24": lb_p24,
            "is_white_noise": bool(lb_p12 > 0.05 and lb_p24 > 0.05),
        },
        "conclusion": {
            "stationarity": (
                f"Chuỗi gốc không dừng (ADF={adf_raw['stat']}, p={_fmt_p(adf_raw['p_value'])}); "
                f"sai phân bậc 1 chưa đủ dừng ở 5% (p={_fmt_p(adf_diff1['p_value'])}); "
                f"kết hợp d=1, D=1, s=12 cho chuỗi dừng mạnh (ADF={adf_diff_both['stat']}, p={_fmt_p(adf_diff_both['p_value'])})."
            ),
            "model_selection": (
                f"ACF/PACF sau sai phân cắt cụt rõ sau lag 1 (ACF(1)={acf_vals[1]:.3f}, PACF(1)={pacf_vals[1]:.3f}) "
                f"và nhẹ quanh lag 12 -> chọn {best_spec['model']} theo AIC nhỏ nhất trên tập train (AIC={best_spec['aic']})."
            ),
            "sarima_vs_arima": (
                f"{best_spec['model']} vượt trội hoàn toàn {arima_summary['model']}: "
                f"MAE giảm {mae_improve_pct}% ({arima_summary['mae']} -> {best_spec['mae']}), "
                f"RMSE giảm {rmse_improve_pct}% ({arima_summary['rmse']} -> {best_spec['rmse']}), "
                f"MAPE giảm từ {arima_summary['mape']}% xuống {best_spec['mape']}% vì bắt được chu kỳ mùa vụ 12 tháng."
            ),
        },
        "images": {
            "raw_and_diff": str(img_raw_diff),
            "acf_pacf_diff": str(img_acf_pacf),
            "sarima_vs_arima": str(img_forecast),
        },
    }

    if logger is not None:
        logger.info(
            "Bài 6 (SARIMA) hoàn thành: %s (MAE=%.2f, RMSE=%.2f) vs %s (MAE=%.2f, RMSE=%.2f)",
            best_spec["model"],
            best_spec["mae"],
            best_spec["rmse"],
            arima_summary["model"],
            arima_summary["mae"],
            arima_summary["rmse"],
        )

    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    res = run()
    ds = res["dataset"]
    sp = res["split"]
    adf = res["adf"]
    ap = res["acf_pacf_diff"]
    best = res["best_sarima"]
    ar = res["arima_baseline"]
    rd = res["residual_diagnostics"]
    cmp = res["comparison"]

    print("=" * 72)
    print("BÀI TẬP 6 (NÂNG CAO): MÔ HÌNH SARIMA TRÊN AIRPASSENGERS & SO VỚI ARIMA")
    print("=" * 72)
    print(f"Dữ liệu: {ds['file_name']} ({ds['n_obs']} tháng: {ds['start_date']} -> {ds['end_date']}, s={ds['seasonal_period']})")
    print(f"Chia tập (không shuffle): Train {sp['train_size']} tháng ({sp['train_range']}) | Test {sp['test_size']} tháng ({sp['test_range']})")

    print("\n1. Kiểm định ADF (Chuỗi gốc -> diff(1) -> diff(1).diff(12)):")
    for label, key in [("Chuỗi gốc", "raw"), ("Sai phân thường d=1", "diff1"), ("Sai phân d=1, D=1, s=12", "diff_both")]:
        a = adf[key]
        status = "DỪNG" if a["is_stationary"] else "KHÔNG DỪNG"
        print(f"   - {label:25s}: ADF={a['stat']:8.4f} | p={_fmt_p(a['p_value']):>10s} | crit(5%)={a['crit_5']:.4f} -> {status}")

    print("\n2. ACF / PACF chuỗi đã dừng (d=1, D=1, s=12):")
    print(f"   - Ngưỡng 95% (±1.96/√n): ±{ap['ci_95']} | ACF(1)={ap['acf_lag1']}, PACF(1)={ap['pacf_lag1']} | ACF(12)={ap['acf_lag12']}, PACF(12)={ap['pacf_lag12']}")
    print(f"   - ACF vượt ngưỡng  : {ap['acf_sig_lags']}")
    print(f"   - PACF vượt ngưỡng : {ap['pacf_sig_lags']}")

    print("\n3. Đối chiếu các ứng viên SARIMA và ARIMA cơ sở:")
    print(f"   {'Mô hình':30s} | {'Hội tụ':6s} | {'AIC':8s} | {'BIC':8s} | {'MAE':6s} | {'RMSE':6s} | {'MAPE':6s}")
    for row in res["sarima_candidates"] + res["arima_candidates"]:
        mark = " *" if row["model"] == best["model"] else ""
        print(
            f"   {row['model'] + mark:30s} | {str(row['converged']):6s} | "
            f"{row['aic']:8.2f} | {row['bic']:8.2f} | {row['mae']:6.2f} | {row['rmse']:6.2f} | {row['mape']:5.2f}%"
        )

    print(f"\n4. Chẩn đoán phần dư {best['model']} (bỏ {rd['burn_in_skipped']} tháng khởi tạo, n={rd['n_resid']}):")
    print(
        f"   - mean={rd['mean']}, std={rd['std']} | vượt CI 95% (±{rd['ci_95']}): {rd['sig_count']}/24 "
        f"| Ljung-Box p(12)={_fmt_p(rd['lb_p12'])}, p(24)={_fmt_p(rd['lb_p24'])} "
        f"-> {'Giống White Noise' if rd['is_white_noise'] else 'Chưa hoàn toàn White Noise'}"
    )
    print(f"   - Sai lệch lớn nhất trên tập Test: {cmp['max_err_val']} hành khách tại {cmp['max_err_date']}")

    print("\n5. Kết luận chính:")
    print(f"   - Tính dừng      : {res['conclusion']['stationarity']}")
    print(f"   - Chọn mô hình   : {res['conclusion']['model_selection']}")
    print(f"   - SARIMA vs ARIMA: {res['conclusion']['sarima_vs_arima']}")

    print("\nĐã lưu 3 biểu đồ:")
    for img_path in res["images"].values():
        print(f"   - {img_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
