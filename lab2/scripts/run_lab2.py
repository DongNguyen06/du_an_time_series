"""Kịch bản chạy toàn trình Lab 2: gọi lần lượt 7 module (bai1..bai7), ghi log, xuất HTML và bảng ACF/PACF (.md)."""

from contextlib import redirect_stdout
from io import StringIO
import logging
from pathlib import Path
import sys
import time
import warnings

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB2_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bai1_eda
import bai2_adf
import bai3_diff_adf
import bai4_acf_pacf
import bai5_arima
import bai6_sarima
import bai7_report


def _setup_logger(log_path: Path) -> logging.Logger:
    """Cấu hình logger ghi đồng thời ra terminal và tệp logs/lab2_run.log."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("lab2_pipeline")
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

    a10_path = LAB2_DIR / "data" / "raw" / "a10.csv"
    ap_path = LAB2_DIR / "data" / "raw" / "airline-passengers.csv"
    img_dir = LAB2_DIR / "docs" / "images"
    report_path = LAB2_DIR / "docs" / "report" / "bao_cao_lab2.html"
    md_path = LAB2_DIR / "docs" / "report" / "acf_pacf_values.md"
    log_path = LAB2_DIR / "logs" / "lab2_run.log"

    img_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    log = _setup_logger(log_path)
    log.info("=== BẮT ĐẦU CHẠY TOÀN TRÌNH LAB 2 (7 MODULE TÁCH RIÊNG) ===")
    log.info("Dataset 1: %s | Dataset 2: %s", a10_path, ap_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # Bài 1: EDA a10.csv
        b1 = bai1_eda.run(data_path=a10_path, images_dir=img_dir, logger=log)
        m1 = b1["metrics"]
        log.info(
            "[BÀI 1 - EDA a10] n=%d (%s -> %s, missing=%d) | min=%.4f, max=%.4f | TB %d=%.2f -> %d=%.2f (%.2fx) | đỉnh T%d, đáy T%d",
            m1["n_obs"], m1["start_date"], m1["end_date"], m1["missing_count"],
            m1["min_val"], m1["max_val"], m1["first_full_year"], m1["mean_first_full_year"],
            m1["last_full_year"], m1["mean_last_full_year"], m1["growth_ratio"],
            m1["peak_month"], m1["trough_month"],
        )

        # Bài 2: ADF chuỗi gốc a10.csv
        b2 = bai2_adf.run(data_path=a10_path, logger=log)
        log.info(
            "[BÀI 2 - ADF GỐC] ADF=%.4f | p=%.6g | crit(1%%=%.4f, 5%%=%.4f, 10%%=%.4f) -> %s",
            b2["adf_stat"], b2["p_value"],
            b2["critical_values"]["1%"], b2["critical_values"]["5%"], b2["critical_values"]["10%"],
            b2["verdict"],
        )

        # Bài 3: Sai phân bậc 1 & ADF lần 2
        b3 = bai3_diff_adf.run(data_path=a10_path, images_dir=img_dir, logger=log)
        log.info(
            "[BÀI 3 - SAI PHÂN] y.diff(1): ADF=%.4f p=%.4g | log(y).diff(1): ADF=%.4f p=%.4g -> d=%s (%s)",
            b3["adf_diff1"]["adf_stat"], b3["adf_diff1"]["p_value"],
            b3["adf_log_diff1"]["adf_stat"], b3["adf_log_diff1"]["p_value"],
            b3["selected_d"], b3["series_used"],
        )

        # Bài 4: ACF & PACF của log(a10).diff(1)
        with redirect_stdout(StringIO()):
            b4 = bai4_acf_pacf.run(data_path=a10_path, images_dir=img_dir)
        log.info(
            "[BÀI 4 - ACF/PACF] n=%d | CI 95%%=±%.4f | ACF vượt=%d | PACF vượt=%d | gợi ý=%s",
            b4["n_stationary"], b4["ci_95"], len(b4["sig_acf"]), len(b4["sig_pacf"]), b4["suggested_models"],
        )

        # Bài 5: ARIMA trên log(a10) (80/20)
        b5 = bai5_arima.run(data_path=a10_path, images_dir=img_dir, logger=log)
        best5 = b5["best_model"]
        rd5 = b5["residual_diagnostics"]
        log.info(
            "[BÀI 5 - ARIMA] Train=%d / Test=%d | chọn %s (AIC=%.2f, BIC=%.2f) | MAE=%.2f RMSE=%.2f MAPE=%.2f%% | Resid LB p12=%.2e",
            b5["split"]["train_size"], b5["split"]["test_size"], best5["model"],
            best5["aic"], best5["bic"], best5["mae"], best5["rmse"], best5["mape"], rd5["lb_p12"],
        )

        # Bài 6: SARIMA nâng cao trên AirPassengers (80/20)
        b6 = bai6_sarima.run(data_path=ap_path, images_dir=img_dir, logger=log)
        best6 = b6["best_sarima"]
        ar6 = b6["arima_baseline"]
        rd6 = b6["residual_diagnostics"]
        log.info(
            "[BÀI 6 - SARIMA] ADF gốc p=%.4f -> d=1 p=%.4f -> d=1,D=1,s=12 p=%.2e",
            b6["adf"]["raw"]["p_value"], b6["adf"]["diff1"]["p_value"], b6["adf"]["diff_both"]["p_value"],
        )
        log.info(
            "[BÀI 6 - SO SÁNH] %s (AIC=%.2f, MAE=%.2f, RMSE=%.2f, MAPE=%.2f%%) vs %s (MAE=%.2f, RMSE=%.2f, MAPE=%.2f%%) | Resid LB p12=%.4f",
            best6["model"], best6["aic"], best6["mae"], best6["rmse"], best6["mape"],
            ar6["model"], ar6["mae"], ar6["rmse"], ar6["mape"], rd6["lb_p12"],
        )

        # Bài 7: Báo cáo HTML tự chứa + bảng số liệu ACF/PACF (.md)
        results = {
            "bai1": b1,
            "bai2": b2,
            "bai3": b3,
            "bai4": b4,
            "bai5": b5,
            "bai6": b6,
        }
        out = bai7_report.run(
            results,
            output_html=report_path,
            output_md=md_path,
            a10_path=a10_path,
            ap_path=ap_path,
            logger=log,
        )

    elapsed = time.perf_counter() - t0
    log.info(
        "[BÀI 7 - ĐẦU RA] HTML=%s (%.1f KB) | MD=%s (%.1f KB)",
        out["html"], out["html"].stat().st_size / 1024,
        out["acf_pacf_md"], out["acf_pacf_md"].stat().st_size / 1024,
    )
    log.info("=== HOÀN TẤT TOÀN BỘ LAB 2 TRONG %.2f GIÂY ===", elapsed)


if __name__ == "__main__":
    main()
