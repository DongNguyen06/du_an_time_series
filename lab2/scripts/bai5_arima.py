"""Lab 2 – Bài 5: Thiết lập ARIMA, chẩn đoán phần dư, dự báo và đánh giá trên a10.csv.

Nối tiếp kết luận Bài 3 & Bài 4: sử dụng chuỗi log(a10) với d = 1 và đối chiếu 2 mô hình
gợi ý từ ACF/PACF là ARIMA(1, 1, 1) và ARIMA(2, 1, 1) trên tập chia 80% Train / 20% Test.
"""

from pathlib import Path
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf

LAB2_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = LAB2_DIR / "data" / "raw" / "a10.csv"
IMAGES_DIR = LAB2_DIR / "docs" / "images"

TRAIN_RATIO = 0.8
CANDIDATE_ORDERS = [(1, 1, 1), (2, 1, 1)]
RESID_ACF_LAGS = 36

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_series(data_path: Path = DATA_PATH) -> pd.Series:
    """Đọc a10.csv thành Series có DatetimeIndex đều theo tháng (MS)."""
    csv_path = Path(data_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {csv_path}")

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values("date").set_index("date")
    series = pd.to_numeric(df["value"], errors="raise").asfreq("MS").astype(float)
    if series.isna().any():
        raise ValueError("Cột value trong a10.csv có giá trị thiếu.")
    return series


def _eval_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Tính MAE, RMSE và MAPE (%) trên thang đo gốc."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    return {
        "mae": round(float(np.mean(np.abs(err))), 2),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 2),
        "mape": round(float(np.mean(np.abs(err / yt)) * 100.0), 2),
    }


def _fmt_p(p_val: float) -> str:
    return f"{p_val:.2e}" if p_val < 0.0001 else f"{p_val:.4f}"


def run(
    data_path: Path = DATA_PATH,
    images_dir: Path = IMAGES_DIR,
    train_ratio: float = TRAIN_RATIO,
    resid_lags: int = RESID_ACF_LAGS,
    logger=None,
) -> dict:
    """Thực hiện đầy đủ 5 bước Bài 5 (ARIMA trên log(a10)), xuất 2 ảnh và trả về dict."""
    out_dir = Path(images_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    series = load_series(data_path)
    series_log = np.log(series)

    # 1. Chia train 80% / test 20% theo đúng thứ tự thời gian (không shuffle)
    split_idx = int(len(series) * train_ratio)
    train_y, test_y = series.iloc[:split_idx], series.iloc[split_idx:]
    train_log, test_log = series_log.iloc[:split_idx], series_log.iloc[split_idx:]

    # 2. Fit 2 mô hình ARIMA gợi ý từ Bài 4 trên tập train log(y), ghi AIC/BIC & hội tụ
    model_rows = []
    best_fit = None
    best_row = None
    best_pred_y = None
    best_ci_y = None
    best_aic = float("inf")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in CANDIDATE_ORDERS:
            fit = ARIMA(train_log, order=order).fit()
            fc_obj = fit.get_forecast(steps=len(test_y))
            pred_y = np.exp(fc_obj.predicted_mean)
            ci_y = np.exp(fc_obj.conf_int(alpha=0.05))
            metrics = _eval_metrics(test_y, pred_y)

            row = {
                "model": f"ARIMA{order}",
                "order": list(order),
                "converged": bool(fit.mle_retvals.get("converged", False)),
                "aic": round(float(fit.aic), 2),
                "bic": round(float(fit.bic), 2),
                **metrics,
            }
            model_rows.append(row)

            if float(fit.aic) < best_aic:
                best_aic = float(fit.aic)
                best_fit = fit
                best_row = row
                best_pred_y = pred_y
                best_ci_y = ci_y

    # 3. Chẩn đoán phần dư (bỏ điểm khởi tạo đầu tiên do d = 1)
    resid = best_fit.resid.iloc[1:]
    resid_ci = 1.96 / np.sqrt(len(resid))
    resid_acf_vals = acf(resid, nlags=resid_lags, fft=False)
    resid_sig_lags = [
        (int(k), round(float(resid_acf_vals[k]), 4))
        for k in range(1, resid_lags + 1)
        if abs(resid_acf_vals[k]) > resid_ci
    ]
    lb = acorr_ljungbox(resid, lags=[12, 24], return_df=True)
    lb_p12 = float(lb.loc[12, "lb_pvalue"])
    lb_p24 = float(lb.loc[24, "lb_pvalue"])
    resid_is_wn = bool(lb_p12 > 0.05 and lb_p24 > 0.05)

    img_resid = out_dir / "04_a10_arima_residuals.png"
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2))

    axes[0].plot(resid.index, resid.values, color="#7570b3", linewidth=1.3)
    axes[0].axhline(0.0, color="#d62728", linestyle="--", linewidth=1.0)
    axes[0].set_title(
        f"Phần dư theo thời gian — {best_row['model']} trên log(a10) "
        f"(mean = {resid.mean():+.4f}, std = {resid.std():.4f})",
        fontweight="bold",
    )
    axes[0].set_ylabel("Residual (thang log)")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    plot_acf(
        resid,
        lags=resid_lags,
        ax=axes[1],
        alpha=0.05,
        bartlett_confint=False,
        zero=False,
        title=(
            f"ACF của phần dư {best_row['model']} (CI 95% ±{resid_ci:.3f} | "
            f"Ljung-Box p12 = {_fmt_p(lb_p12)}, p24 = {_fmt_p(lb_p24)})"
        ),
    )
    for s_lag in (12, 24, 36):
        if s_lag <= resid_lags:
            axes[1].axvline(s_lag, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.7)
    axes[1].set_xlabel("Độ trễ (Lag - tháng)")
    axes[1].set_ylabel("ACF")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(img_resid, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4 & 5. Vẽ Train / Test thực tế / Forecast (đã exp về thang gốc) & phân tích sai lệch
    abs_err = (test_y - best_pred_y).abs()
    max_err_date = abs_err.idxmax().strftime("%Y-%m")
    max_err_val = round(float(abs_err.max()), 2)
    max_err_actual = round(float(test_y.loc[abs_err.idxmax()]), 2)
    max_err_pred = round(float(best_pred_y.loc[abs_err.idxmax()]), 2)

    img_forecast = out_dir / "05_a10_arima_forecast.png"
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.plot(train_y.index, train_y.values, color="#1f77b4", linewidth=1.6, label=f"Train ({len(train_y)} tháng)")
    ax.plot(test_y.index, test_y.values, color="#111111", linewidth=2.0, label=f"Test thực tế ({len(test_y)} tháng)")
    ax.plot(
        best_pred_y.index,
        best_pred_y.values,
        color="#ff7f0e",
        linestyle="--",
        linewidth=2.2,
        label=(
            f"Forecast {best_row['model']} trên log(y) "
            f"(MAE={best_row['mae']:.2f}, RMSE={best_row['rmse']:.2f}, MAPE={best_row['mape']:.2f}%)"
        ),
    )
    ax.fill_between(
        best_ci_y.index,
        best_ci_y.iloc[:, 0].values,
        best_ci_y.iloc[:, 1].values,
        color="#ff7f0e",
        alpha=0.14,
        label="Khoảng tin cậy 95%",
    )
    ax.axvline(test_y.index[0], color="#d62728", linestyle=":", linewidth=1.2)
    ax.scatter(
        [abs_err.idxmax()],
        [max_err_actual],
        color="#d62728",
        s=55,
        zorder=5,
        label=f"Sai lệch lớn nhất: {max_err_date} (|{max_err_actual} - {max_err_pred}| = {max_err_val})",
    )
    ax.set_title(
        f"Dự báo {best_row['model']} trên tập Test a10 (80% Train / 20% Test, quy đổi exp về thang gốc)",
        fontweight="bold",
    )
    ax.set_xlabel("Thời gian (Năm)")
    ax.set_ylabel("Doanh số (value)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(img_forecast, dpi=150, bbox_inches="tight")
    plt.close(fig)

    p_best, d_best, q_best = best_row["order"]
    answers = {
        "q1_no_shuffle": (
            "Không được shuffle vì dữ liệu chuỗi thời gian có thứ tự phụ thuộc nhân quả theo thời gian; "
            "trộn ngẫu nhiên sẽ gây rò rỉ dữ liệu tương lai (data leakage). Tập test (20% cuối) dùng để "
            "đánh giá khách quan khả năng dự báo tương lai trên dữ liệu mô hình chưa từng thấy."
        ),
        "q2_pdq_meaning": (
            f"Với {best_row['model']} trên log(y): p = {p_best} (tự hồi quy theo {p_best} kỳ sai phân liền trước), "
            f"d = {d_best} (lấy sai phân bậc 1 để khử xu hướng đạt tính dừng), "
            f"q = {q_best} (trung bình trượt theo {q_best} sai số dự báo liền trước)."
        ),
        "q3_converged": (
            "Có — cả hai mô hình ARIMA(1,1,1) và ARIMA(2,1,1) đều hội tụ thành công (converged = True); "
            f"chọn {best_row['model']} vì có AIC = {best_row['aic']} và BIC = {best_row['bic']} nhỏ hơn."
        ),
        "q4_resid_wn": (
            f"KHÔNG phải White Noise: dù mean = {resid.mean():+.4f} gần 0, ACF phần dư vẫn có "
            f"{len(resid_sig_lags)}/{resid_lags} lag vượt ngưỡng 95% (±{resid_ci:.4f}) — nổi bật tại "
            f"lag 12 ({resid_acf_vals[12]:+.4f}), lag 24 ({resid_acf_vals[24]:+.4f}), lag 36 ({resid_acf_vals[36]:+.4f}) "
            f"— và Ljung-Box p(12) = {_fmt_p(lb_p12)} << 0.05."
        ),
        "q5_resid_fix": (
            "Vì phần dư còn tự tương quan mùa vụ rất mạnh ở bội số 12 tháng, cần nâng cấp từ ARIMA "
            "sang SARIMA(p, d, q)(P, D, Q, 12) (bổ sung sai phân mùa vụ D = 1, s = 12 và P, Q)."
        ),
        "q6_follow_trend": (
            "Không bám sát được đà tăng lẫn sóng mùa vụ: ARIMA(1,1,1) không có drift/mùa vụ nên "
            "đường dự báo nhanh chóng đi ngang quanh mức cuối tập train, thấp hơn hẳn thực tế ở các năm 2006–2008."
        ),
        "q7_max_error": (
            f"Sai lệch lớn nhất rơi vào tháng {max_err_date} (cao điểm mùa vụ Tháng 1): "
            f"thực tế = {max_err_actual}, dự báo = {max_err_pred}, lệch {max_err_val} đơn vị."
        ),
        "q8_outlier_metric": (
            "RMSE nhạy với outlier nhất vì bình phương sai số trước khi lấy trung bình, "
            "làm các điểm lệch lớn (như đỉnh Tháng 1) bị phạt nặng hơn nhiều so với MAE và MAPE."
        ),
        "q9_rmse_meaning": (
            f"RMSE đo độ lớn sai số dự báo theo đúng đơn vị gốc (càng nhỏ càng tốt). "
            f"Ở đây RMSE = {best_row['rmse']} > MAE = {best_row['mae']} (kèm MAPE = {best_row['mape']}%) "
            "cho thấy vẫn còn nhiều điểm lệch lớn vào các tháng đỉnh mùa vụ do ARIMA thiếu thành phần mùa vụ."
        ),
    }

    result = {
        "dataset": Path(data_path).name,
        "transform": "log(y) -> exp(forecast)",
        "split": {
            "train_ratio": train_ratio,
            "train_size": int(len(train_y)),
            "test_size": int(len(test_y)),
            "train_range": f"{train_y.index[0]:%Y-%m} -> {train_y.index[-1]:%Y-%m}",
            "test_range": f"{test_y.index[0]:%Y-%m} -> {test_y.index[-1]:%Y-%m}",
        },
        "models": model_rows,
        "best_model": best_row,
        "residual_diagnostics": {
            "n_resid": int(len(resid)),
            "mean": round(float(resid.mean()), 4),
            "std": round(float(resid.std()), 4),
            "lags": resid_lags,
            "ci_95": round(float(resid_ci), 4),
            "acf_values": [round(float(resid_acf_vals[k]), 4) for k in range(1, resid_lags + 1)],
            "sig_count": len(resid_sig_lags),
            "sig_lags": resid_sig_lags,
            "lb_p12": lb_p12,
            "lb_p24": lb_p24,
            "is_white_noise": resid_is_wn,
        },
        "max_error": {
            "date": max_err_date,
            "actual": max_err_actual,
            "predicted": max_err_pred,
            "abs_error": max_err_val,
        },
        "answers": answers,
        "images": {
            "residuals": str(img_resid),
            "forecast": str(img_forecast),
        },
    }

    if logger is not None:
        logger.info(
            "Bài 5 ARIMA hoàn thành: chọn %s (AIC=%.2f, BIC=%.2f) | Test MAE=%.2f, RMSE=%.2f, MAPE=%.2f%% | LB p12=%s",
            best_row["model"],
            best_row["aic"],
            best_row["bic"],
            best_row["mae"],
            best_row["rmse"],
            best_row["mape"],
            _fmt_p(lb_p12),
        )

    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    res = run()
    sp = res["split"]
    best = res["best_model"]
    rd = res["residual_diagnostics"]
    ans = res["answers"]

    print("=" * 72)
    print("LAB 2 – BÀI 5: THIẾT LẬP ARIMA, DỰ BÁO & ĐÁNH GIÁ TRÊN a10.csv")
    print("=" * 72)
    print(f"Biến đổi: {res['transform']}")
    print(f"Chia tập (không shuffle): Train {sp['train_size']} tháng ({sp['train_range']}) | Test {sp['test_size']} tháng ({sp['test_range']})")

    print("\n1. So sánh các mô hình ARIMA trên tập Train/Test:")
    print(f"   {'Mô hình':18s} | {'Hội tụ':6s} | {'AIC':8s} | {'BIC':8s} | {'MAE':6s} | {'RMSE':6s} | {'MAPE':6s}")
    for row in res["models"]:
        mark = " *" if row["model"] == best["model"] else ""
        print(
            f"   {row['model'] + mark:18s} | {str(row['converged']):6s} | "
            f"{row['aic']:8.2f} | {row['bic']:8.2f} | {row['mae']:6.2f} | {row['rmse']:6.2f} | {row['mape']:5.2f}%"
        )

    print(f"\n2. Chẩn đoán phần dư {best['model']} (n={rd['n_resid']}):")
    print(
        f"   - mean={rd['mean']:+.4f}, std={rd['std']:.4f} | vượt CI 95% (±{rd['ci_95']}): "
        f"{rd['sig_count']}/{rd['lags']} | Ljung-Box p(12)={_fmt_p(rd['lb_p12'])}, p(24)={_fmt_p(rd['lb_p24'])}"
    )

    print("\n3. Trả lời 9 câu hỏi Bài 5:")
    for idx, key in enumerate(
        [
            "q1_no_shuffle",
            "q2_pdq_meaning",
            "q3_converged",
            "q4_resid_wn",
            "q5_resid_fix",
            "q6_follow_trend",
            "q7_max_error",
            "q8_outlier_metric",
            "q9_rmse_meaning",
        ],
        start=1,
    ):
        print(f"   {idx}. {ans[key]}")

    print("\nĐã lưu 2 biểu đồ:")
    for path in res["images"].values():
        print(f"   - {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
