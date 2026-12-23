"""Kịch bản chạy toàn trình Lab 1: gọi lần lượt 6 module tách riêng (bai1..bai6), ghi log và xuất HTML."""

from contextlib import redirect_stdout
from io import StringIO
import logging
from pathlib import Path
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB1_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bai1_acf_pacf
import bai2_white_noise
import bai3_decomposition
import bai4_data_quality
import bai5_visualization
import bai6_report


def _setup_logger(log_path: Path) -> logging.Logger:
    """Cấu hình logger ghi đồng thời ra terminal và tệp logs/lab1_run.log."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("lab1_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main() -> None:
    t0 = time.perf_counter()

    csv_path = LAB1_DIR / "data" / "raw" / "AirPassengers.csv"
    img_dir = LAB1_DIR / "docs" / "images"
    report_path = LAB1_DIR / "docs" / "report" / "bao_cao_lab1.html"
    log_path = LAB1_DIR / "logs" / "lab1_run.log"

    img_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    log = _setup_logger(log_path)
    log.info("=== BẮT ĐẦU CHẠY TOÀN TRÌNH LAB 1 (6 MODULE TÁCH RIÊNG) ===")
    log.info("Dữ liệu đầu vào: %s", csv_path)

    # Bài 1: Tải dữ liệu & ACF/PACF
    b1 = bai1_acf_pacf.run(data_path=csv_path, images_dir=img_dir, logger=log)
    ds = b1["dataset"]
    log.info(
        "[BÀI TẬP 1 - DATASET] shape=%s | cols=%s | missing=%s | %s -> %s (%d tháng, freq=%s)",
        ds["shape"], ds["columns"], ds["missing_raw"], ds["start_date"], ds["end_date"], ds["count"], ds["freq"],
    )
    log.info(
        "[BÀI TẬP 1 - THỐNG KÊ] min=%.2f (%s) | max=%.2f (%s) | mean=%.2f | std=%.2f | median=%.2f",
        ds["min"], ds["min_date"], ds["max"], ds["max_date"], ds["mean"], ds["std"], ds["median"],
    )
    log.info("[BÀI TẬP 1 - head(5)]:\n%s", ds["head_text"])
    log.info("[BÀI TẬP 1 - info()]:\n%s", ds["info_text"])
    log.info(
        "[BÀI TẬP 1 - ACF/PACF] lags=%d | ACF vượt 95%% (Bartlett): %d/%d | PACF vượt 95%%: %d/%d | Top 5 PACF: %s",
        b1["lags"], b1["acf_sig_count"], b1["lags"], b1["pacf_sig_count"], b1["lags"], b1["top_pacf_lags"],
    )
    log.info("[BÀI TẬP 1 - ACF tiêu biểu] %s", b1["acf_key"])

    # Bài 2: White Noise vs AirPassengers
    b2 = bai2_white_noise.run(data_path=csv_path, images_dir=img_dir, logger=log)
    wn = b2["white_noise"]
    ap2 = b2["air_passengers"]
    log.info(
        "[BÀI TẬP 2 - WHITE NOISE] n=%d, seed=%d | mean=%.4f, std=%.4f | vượt 95%%: %d/%d (±%.4f) | Ljung-Box(40) p=%.4f",
        b2["n_points"], b2["seed"], wn["mean"], wn["std"],
        wn["sig_count"], b2["lags"], wn["ci_bound"], wn["ljung_box"][b2["lags"]]["p_value"],
    )
    log.info(
        "[BÀI TẬP 2 - AIRPASSENGERS] vượt 95%% (±%.4f): %d/%d | ACF(1)=%.4f, ACF(12)=%.4f | Ljung-Box(40) Q=%.1f, p=%.2e",
        ap2["ci_bound"], ap2["sig_count"], b2["lags"],
        ap2["acf_key"]["1"], ap2["acf_key"]["12"],
        ap2["ljung_box"][b2["lags"]]["stat"], ap2["ljung_box"][b2["lags"]]["p_value"],
    )

    # Bài 3: Phân rã Classical Multiplicative & ACF phần dư
    with redirect_stdout(StringIO()):
        b3 = bai3_decomposition.run(data_path=csv_path, images_dir=img_dir)
    log.info(
        "[BÀI TẬP 3 - DECOMPOSITION] Trend: %.2f -> %.2f (+%.2f%%) | Seasonal: đỉnh T%d (%.4f), đáy T%d (%.4f), biên độ %.2f%%",
        b3["trend_start"], b3["trend_end"], b3["trend_pct"],
        b3["peak_month"], b3["peak_val"], b3["trough_month"], b3["trough_val"], b3["seasonal_range_pct"],
    )
    log.info(
        "[BÀI TẬP 3 - RESIDUAL] mean=%.4f, std=%.4f | vượt 95%% (±%.4f): %d/36 | Ljung-Box p(12)=%.2e, p(24)=%.2e",
        b3["resid_mean"], b3["resid_std"], b3["ci_95"], b3["n_sig_lags"], b3["lb_p12"], b3["lb_p24"],
    )

    # Bài 4: Chất lượng dữ liệu (Missing & Outliers)
    b4 = bai4_data_quality.run(data_path=csv_path, images_dir=img_dir, logger=log)
    m4 = b4["missing"]
    o_raw = b4["outliers_raw"]
    o_sim = b4["outliers_simulated"]
    log.info(
        "[BÀI TẬP 4 - MISSING] raw isna().sum()=%d | giả lập=%d (%s) | ffill MAE=%.2f RMSE=%.2f | interp MAE=%.2f RMSE=%.2f",
        m4["raw_missing_count"], m4["simulated_missing_count"], m4["dates"],
        m4["ffill_mae"], m4["ffill_rmse"], m4["interp_mae"], m4["interp_rmse"],
    )
    log.info(
        "[BÀI TẬP 4 - OUTLIERS GỐC] Z-score(|z|>3)=%d (max|z|=%.3f) | IQR=%d (bounds=%s) | Rolling(w=%d)=%d",
        o_raw["z_count"], o_raw["z_max_abs"], o_raw["iqr_count"], o_raw["iqr_bounds"], b4["window"], o_raw["roll_count"],
    )
    log.info(
        "[BÀI TẬP 4 - OUTLIERS GIẢ LẬP ×%.1f] Z-score=%s | IQR=%s | Rolling=%s | cleaned MAE=%.2f",
        o_sim["factor"], o_sim["z_dates"], o_sim["iqr_dates"], o_sim["roll_dates"], o_sim["cleaned_mae"],
    )

    # Bài 5: Trực quan hóa dữ liệu
    b5 = bai5_visualization.run(data_path=csv_path, images_dir=img_dir, logger=log)
    m5 = b5["metrics"]
    log.info(
        "[BÀI TẬP 5 - TRỰC QUAN HÓA] TB 1949=%.2f -> 1960=%.2f (gấp %.2fx, CAGR=%.2f%%) | Rolling mean %.2f -> %.2f | std %.2f -> %.2f",
        m5["mean_1949"], m5["mean_1960"], m5["growth_ratio"], m5["cagr_pct"],
        m5["rolling_mean_start"], m5["rolling_mean_end"], m5["rolling_std_start"], m5["rolling_std_end"],
    )
    log.info(
        "[BÀI TẬP 5 - MÙA VỤ & YOY] Cao điểm T%d (%.2f), T%d (%.2f) | Thấp điểm T%d (%.2f) | YoY chậm nhất %d (+%.2f%%)",
        m5["peak_month_1"], m5["peak_month_1_avg"], m5["peak_month_2"], m5["peak_month_2_avg"],
        m5["trough_month"], m5["trough_month_avg"], m5["slowest_yoy_year"], m5["slowest_yoy_pct"],
    )

    # Bài 6: Báo cáo HTML tự chứa 7 mục
    results = {
        "bai1": b1,
        "bai2": b2,
        "bai3": b3,
        "bai4": b4,
        "bai5": b5,
    }
    html_file = bai6_report.run(results, output_html=report_path, logger=log)
    elapsed = time.perf_counter() - t0
    log.info("[BÀI TẬP 6 - BÁO CÁO HTML] %s (%.1f KB)", html_file, html_file.stat().st_size / 1024)
    log.info("=== HOÀN TẤT TOÀN BỘ LAB 1 TRONG %.2f GIÂY ===", elapsed)


if __name__ == "__main__":
    main()
