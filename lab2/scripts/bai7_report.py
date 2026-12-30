"""Lab 2 – Bài 7: Tổng hợp kết quả Bài 1–6 thành báo cáo HTML tự chứa và bảng số liệu ACF/PACF (.md)."""

import base64
from datetime import datetime
from html import escape
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, pacf

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB2_DIR = SCRIPTS_DIR.parent
DEFAULT_A10_PATH = LAB2_DIR / "data" / "raw" / "a10.csv"
DEFAULT_AP_PATH = LAB2_DIR / "data" / "raw" / "airline-passengers.csv"
DEFAULT_REPORT_PATH = LAB2_DIR / "docs" / "report" / "bao_cao_lab2.html"
DEFAULT_MD_PATH = LAB2_DIR / "docs" / "report" / "acf_pacf_values.md"


def _img_block(img_path: str | Path, caption: str) -> str:
    """Đọc ảnh PNG, mã hóa Base64 và tạo thẻ <figure> nhúng trực tiếp vào HTML."""
    b64 = base64.b64encode(Path(img_path).read_bytes()).decode("ascii")
    return (
        '<figure class="chart">'
        f'<img src="data:image/png;base64,{b64}" alt="{escape(caption)}">'
        f"<figcaption>{escape(caption)}</figcaption>"
        "</figure>"
    )


def _fmt_p(p_val: float) -> str:
    if p_val < 0.0001:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def _build_acf_pacf_tables(
    a10_path: Path,
    ap_path: Path,
    b5: dict,
    b6: dict,
) -> dict:
    """Tính đủ bảng số liệu từng lag cho toàn bộ 4 biểu đồ ACF/PACF của Lab 2."""
    # 1. Bài 4: log(a10).diff(1), 36 lags (ACF + PACF)
    df_a10 = pd.read_csv(a10_path, parse_dates=["date"]).sort_values("date").set_index("date")
    y_a10_stat = np.log(pd.to_numeric(df_a10["value"], errors="raise").astype(float)).diff(1).dropna()
    b4_lags = 36
    b4_ci = float(1.96 / np.sqrt(len(y_a10_stat)))
    b4_acf = acf(y_a10_stat, nlags=b4_lags, fft=False)
    b4_pacf = pacf(y_a10_stat, nlags=b4_lags, method="ywm")
    b4_rows = [
        {
            "lag": k,
            "acf": round(float(b4_acf[k]), 4),
            "acf_sig": abs(float(b4_acf[k])) > b4_ci,
            "pacf": round(float(b4_pacf[k]), 4),
            "pacf_sig": abs(float(b4_pacf[k])) > b4_ci,
        }
        for k in range(1, b4_lags + 1)
    ]

    # 2. Bài 5: ACF phần dư ARIMA(1,1,1) trên log(a10), 36 lags
    rd5 = b5["residual_diagnostics"]
    b5_ci = float(rd5["ci_95"])
    b5_rows = [
        {
            "lag": idx,
            "acf": val,
            "acf_sig": abs(val) > b5_ci,
        }
        for idx, val in enumerate(rd5["acf_values"], start=1)
    ]

    # 3. Bài 6a: AirPassengers diff(1).diff(12), 36 lags (ACF + PACF)
    df_ap = pd.read_csv(ap_path)
    df_ap["Month"] = pd.to_datetime(df_ap["Month"], format="%Y-%m")
    s_ap = pd.to_numeric(df_ap.sort_values("Month").set_index("Month")["Passengers"], errors="raise").asfreq("MS").astype(float)
    s_ap_diff = s_ap.diff(1).diff(12).dropna()
    b6_lags = int(b6["acf_pacf_diff"]["lags"])
    b6_ci = float(1.96 / np.sqrt(len(s_ap_diff)))
    b6_acf = acf(s_ap_diff, nlags=b6_lags, fft=False)
    b6_pacf = pacf(s_ap_diff, nlags=b6_lags, method="ywm")
    b6_diff_rows = [
        {
            "lag": k,
            "acf": round(float(b6_acf[k]), 4),
            "acf_sig": abs(float(b6_acf[k])) > b6_ci,
            "pacf": round(float(b6_pacf[k]), 4),
            "pacf_sig": abs(float(b6_pacf[k])) > b6_ci,
        }
        for k in range(1, b6_lags + 1)
    ]

    # 4. Bài 6b: ACF phần dư SARIMA tốt nhất (24 lags, bỏ 13 tháng khởi tạo)
    split_idx = int(b6["split"]["train_size"])
    best_order = tuple(b6["best_sarima"]["order"])
    best_sorder = tuple(b6["best_sarima"]["seasonal_order"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_sarima = SARIMAX(s_ap.iloc[:split_idx], order=best_order, seasonal_order=best_sorder).fit(disp=False)
    burn_in = int(b6["residual_diagnostics"]["burn_in_skipped"])
    resid_sarima = fit_sarima.resid.iloc[burn_in:]
    b6r_lags = 24
    b6r_ci = float(1.96 / np.sqrt(len(resid_sarima)))
    b6r_acf = acf(resid_sarima, nlags=b6r_lags, fft=False)
    b6_resid_rows = [
        {
            "lag": k,
            "acf": round(float(b6r_acf[k]), 4),
            "acf_sig": abs(float(b6r_acf[k])) > b6r_ci,
        }
        for k in range(1, b6r_lags + 1)
    ]

    return {
        "bai4": {"title": "Bài 4 — ACF & PACF của log(a10).diff(1)", "n": len(y_a10_stat), "ci": round(b4_ci, 4), "rows": b4_rows},
        "bai5_resid": {"title": f"Bài 5 — ACF phần dư {b5['best_model']['model']} trên log(a10)", "n": rd5["n_resid"], "ci": round(b5_ci, 4), "rows": b5_rows},
        "bai6_diff": {"title": "Bài 6 — ACF & PACF của AirPassengers sau sai phân (d=1, D=1, s=12)", "n": len(s_ap_diff), "ci": round(b6_ci, 4), "rows": b6_diff_rows},
        "bai6_resid": {"title": f"Bài 6 — ACF phần dư {b6['best_sarima']['model']} trên AirPassengers", "n": len(resid_sarima), "ci": round(b6r_ci, 4), "rows": b6_resid_rows},
    }


def _md_acf_pacf_table(section: dict, has_pacf: bool) -> str:
    lines = [
        f"## {section['title']}",
        f"- Số quan sát: `{section['n']}` | Ngưỡng tin cậy 95% cố định (`±1.96/√n`): `±{section['ci']:.4f}`",
        "",
    ]
    if has_pacf:
        lines.append("| Lag | ACF | Vượt 95% (ACF) | PACF | Vượt 95% (PACF) |")
        lines.append("|---:|---:|:---:|---:|:---:|")
        for r in section["rows"]:
            a_mark = "**Có**" if r["acf_sig"] else "Không"
            p_mark = "**Có**" if r["pacf_sig"] else "Không"
            lines.append(f"| {r['lag']} | {r['acf']:+.4f} | {a_mark} | {r['pacf']:+.4f} | {p_mark} |")
    else:
        lines.append("| Lag | ACF | Vượt 95% |")
        lines.append("|---:|---:|:---:|")
        for r in section["rows"]:
            a_mark = "**Có**" if r["acf_sig"] else "Không"
            lines.append(f"| {r['lag']} | {r['acf']:+.4f} | {a_mark} |")
    lines.append("")
    return "\n".join(lines)


def _html_lag_details(section: dict, has_pacf: bool, summary_label: str) -> str:
    """Tạo khối <details> gập gọn bảng chi tiết từng lag ngay trong HTML."""
    if has_pacf:
        header = "<tr><th>Lag</th><th>ACF</th><th>Vượt 95% (ACF)</th><th>PACF</th><th>Vượt 95% (PACF)</th></tr>"
        body = "".join(
            f"<tr><td>Lag {r['lag']}</td><td>{r['acf']:+.4f}</td>"
            f"<td>{'<strong>Có</strong>' if r['acf_sig'] else 'Không'}</td>"
            f"<td>{r['pacf']:+.4f}</td>"
            f"<td>{'<strong>Có</strong>' if r['pacf_sig'] else 'Không'}</td></tr>"
            for r in section["rows"]
        )
    else:
        header = "<tr><th>Lag</th><th>ACF</th><th>Vượt 95%</th></tr>"
        body = "".join(
            f"<tr><td>Lag {r['lag']}</td><td>{r['acf']:+.4f}</td>"
            f"<td>{'<strong>Có</strong>' if r['acf_sig'] else 'Không'}</td></tr>"
            for r in section["rows"]
        )
    return (
        '<details class="lag-details">'
        f"<summary>{escape(summary_label)} (ngưỡng 95% ±{section['ci']:.4f}, n = {section['n']})</summary>"
        f'<table class="compact-table"><thead>{header}</thead><tbody>{body}</tbody></table>'
        "</details>"
    )


def _write_acf_pacf_markdown(tables: dict, md_path: Path, generated_at: str) -> Path:
    """Ghi tệp acf_pacf_values.md chứa bảng số liệu đầy đủ từng lag của Lab 2."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(
        [
            "# Bảng số liệu chi tiết ACF & PACF — Lab 2",
            "",
            f"*Tự động xuất bởi `lab2/scripts/bai7_report.py` lúc `{generated_at}`. "
            "Tất cả giá trị dùng cùng công thức với biểu đồ trong `bao_cao_lab2.html` (`ACF` không Bartlett, `PACF` phương pháp `ywm`).*",
            "",
            _md_acf_pacf_table(tables["bai4"], has_pacf=True),
            _md_acf_pacf_table(tables["bai5_resid"], has_pacf=False),
            _md_acf_pacf_table(tables["bai6_diff"], has_pacf=True),
            _md_acf_pacf_table(tables["bai6_resid"], has_pacf=False),
        ]
    )
    md_path.write_text(content, encoding="utf-8")
    return md_path


def run(
    results: dict,
    output_html: Path = DEFAULT_REPORT_PATH,
    output_md: Path = DEFAULT_MD_PATH,
    a10_path: Path = DEFAULT_A10_PATH,
    ap_path: Path = DEFAULT_AP_PATH,
    logger=None,
) -> dict:
    """Dựng báo cáo HTML tự chứa (8 mục) và tệp acf_pacf_values.md từ kết quả Bài 1–6."""
    html_path = Path(output_html)
    md_path = Path(output_md)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    b1 = results["bai1"]
    b2 = results["bai2"]
    b3 = results["bai3"]
    b4 = results["bai4"]
    b5 = results["bai5"]
    b6 = results["bai6"]

    m1 = b1["metrics"]
    sp5 = b5["split"]
    best5 = b5["best_model"]
    rd5 = b5["residual_diagnostics"]
    ans5 = b5["answers"]

    ds6 = b6["dataset"]
    sp6 = b6["split"]
    adf6 = b6["adf"]
    ap6 = b6["acf_pacf_diff"]
    best6 = b6["best_sarima"]
    ar6 = b6["arima_baseline"]
    rd6 = b6["residual_diagnostics"]
    cmp6 = b6["comparison"]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lag_tables = _build_acf_pacf_tables(Path(a10_path), Path(ap_path), b5, b6)
    _write_acf_pacf_markdown(lag_tables, md_path, generated_at)

    # Bảng so sánh mô hình Bài 5
    b5_model_rows = "".join(
        (
            '<tr class="highlight">' if r["model"] == best5["model"] else "<tr>"
        )
        + f"<td><strong>{escape(r['model'])}</strong>{' (chọn)' if r['model'] == best5['model'] else ''}</td>"
        + f"<td>{'Có' if r['converged'] else 'Không'}</td>"
        + f"<td>{r['aic']:.2f}</td><td>{r['bic']:.2f}</td>"
        + f"<td>{r['mae']:.2f}</td><td>{r['rmse']:.2f}</td><td>{r['mape']:.2f}%</td></tr>"
        for r in b5["models"]
    )

    # 9 câu hỏi Bài 5
    q5_labels = [
        ("q1_no_shuffle", "Vì sao không shuffle & vai trò tập test"),
        ("q2_pdq_meaning", "Ý nghĩa p, d, q đã chọn"),
        ("q3_converged", "Mô hình có hội tụ không"),
        ("q4_resid_wn", "Residuals có phải White Noise không"),
        ("q5_resid_fix", "Hướng điều chỉnh khi residuals còn tự tương quan"),
        ("q6_follow_trend", "Dự đoán có bám sát xu hướng không"),
        ("q7_max_error", "Sai lệch lớn nhất ở đâu"),
        ("q8_outlier_metric", "Chỉ số nhạy với outlier nhất"),
        ("q9_rmse_meaning", "RMSE lớn hay nhỏ nói lên điều gì"),
    ]
    q5_html = "".join(
        f"<li><strong>{escape(label)}:</strong> {escape(ans5[key])}</li>"
        for key, label in q5_labels
    )

    # Bảng so sánh mô hình Bài 6 (4 ứng viên SARIMA + 3 ARIMA cơ sở tương ứng)
    b6_model_rows = "".join(
        (
            '<tr class="highlight">' if r["model"] == best6["model"] else "<tr>"
        )
        + (
            f"<td><strong>{escape(r['model'])}</strong>"
            f"{' (chọn)' if r['model'] == best6['model'] else (' (đối chiếu Hình 8)' if r['model'] == ar6['model'] else '')}</td>"
        )
        + f"<td>{'Có' if r['converged'] else 'Không'}</td>"
        + f"<td>{r['aic']:.2f}</td><td>{r['bic']:.2f}</td>"
        + f"<td>{r['mae']:.2f}</td><td>{r['rmse']:.2f}</td><td>{r['mape']:.2f}%</td></tr>"
        for r in (b6["sarima_candidates"] + b6["arima_candidates"])
    )

    # Rút giá trị nổi bật Bài 4 từ bảng lag đã tính
    b4_map = {r["lag"]: r for r in lag_tables["bai4"]["rows"]}
    b4_sig_pacf_small = ", ".join(
        f"lag {lag} ({val:+.4f})" for lag, val in b4["sig_pacf"] if lag <= 6
    ) or "không có"

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Báo cáo Lab 2 — Kiểm định ADF &amp; Mô hình ARIMA / SARIMA</title>
<style>
  :root {{
    --primary: #1b4f72;
    --accent: #2e86c1;
    --bg: #f6f8fa;
    --card: #ffffff;
    --border: #dce3ea;
    --text: #222a33;
    --muted: #5b6775;
    --ok-bg: #eafaf1;
    --ok-border: #27ae60;
    --hi-bg: #eef7ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 16px 48px;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.58;
  }}
  .container {{
    max-width: 1060px;
    margin: 0 auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 30px 36px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.05);
  }}
  header {{
    border-bottom: 3px solid var(--primary);
    padding-bottom: 14px;
    margin-bottom: 20px;
  }}
  header h1 {{
    margin: 0 0 6px;
    font-size: 1.55rem;
    color: var(--primary);
  }}
  header p {{
    margin: 0;
    color: var(--muted);
    font-size: 0.92rem;
  }}
  nav.toc {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 10px 14px;
    background: #f0f5fa;
    border-radius: 8px;
    margin-bottom: 24px;
    font-size: 0.88rem;
  }}
  nav.toc a {{
    text-decoration: none;
    color: var(--primary);
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 4px;
  }}
  nav.toc a:hover {{ background: #dcebf7; }}
  section {{
    margin-bottom: 30px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }}
  section:last-of-type {{ border-bottom: none; }}
  h2 {{
    color: var(--primary);
    font-size: 1.24rem;
    margin: 0 0 10px;
  }}
  h3 {{
    color: #2c3e50;
    font-size: 1.03rem;
    margin: 14px 0 8px;
  }}
  code {{
    background: #f0f3f6;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 0.9em;
  }}
  pre {{
    background: #f4f6f9;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    overflow-x: auto;
    font-size: 0.86rem;
    line-height: 1.45;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin: 12px 0 16px;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .kpi .label {{ font-size: 0.78rem; color: var(--muted); }}
  .kpi .val {{ font-size: 1.02rem; font-weight: 700; color: var(--primary); margin-top: 2px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px;
    font-size: 0.91rem;
  }}
  th, td {{
    border: 1px solid var(--border);
    padding: 7px 10px;
    text-align: left;
  }}
  th {{ background: #f0f5fa; color: var(--primary); font-weight: 600; }}
  tr.highlight td {{ background: var(--hi-bg); }}
  figure.chart {{
    margin: 14px 0;
    padding: 10px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #ffffff;
    text-align: center;
  }}
  figure.chart img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.chart figcaption {{
    margin-top: 8px;
    font-size: 0.87rem;
    color: var(--muted);
    font-style: italic;
  }}
  .note-box {{
    background: #f8fbff;
    border-left: 4px solid var(--accent);
    padding: 11px 16px;
    border-radius: 6px;
    margin: 12px 0;
  }}
  .verdict-box {{
    background: var(--ok-bg);
    border-left: 5px solid var(--ok-border);
    padding: 14px 18px;
    border-radius: 8px;
    margin: 12px 0;
  }}
  details.lag-details {{
    margin: 10px 0 14px;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 12px;
    background: #fafcff;
  }}
  details.lag-details summary {{
    cursor: pointer;
    font-weight: 600;
    color: var(--primary);
    font-size: 0.91rem;
  }}
  table.compact-table {{
    font-size: 0.84rem;
    margin-top: 8px;
  }}
  table.compact-table th, table.compact-table td {{
    padding: 4px 8px;
  }}
  ul, ol {{ padding-left: 20px; margin: 6px 0; }}
  li {{ margin-bottom: 5px; }}
  footer {{
    margin-top: 22px;
    text-align: center;
    font-size: 0.84rem;
    color: var(--muted);
  }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .container {{ border: none; box-shadow: none; padding: 0; }}
    nav.toc {{ display: none; }}
    figure.chart {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>BÁO CÁO LAB 2 — KIỂM ĐỊNH ADF &amp; MÔ HÌNH ARIMA / SARIMA</h1>
    <p>Môn: Phân tích dữ liệu chuỗi thời gian và Dự báo · Dữ liệu: <code>a10.csv</code> &amp; <code>airline-passengers.csv</code> · Xuất lúc: {generated_at}</p>
  </header>

  <nav class="toc">
    <strong>Mục lục:</strong>
    <a href="#muc1">1. Dataset</a>
    <a href="#muc2">2. Bài 1 (EDA)</a>
    <a href="#muc3">3. Bài 2 (ADF gốc)</a>
    <a href="#muc4">4. Bài 3 (Sai phân)</a>
    <a href="#muc5">5. Bài 4 (ACF/PACF)</a>
    <a href="#muc6">6. Bài 5 (ARIMA)</a>
    <a href="#muc7">7. Bài 6 (SARIMA)</a>
    <a href="#muc8">8. Kết luận</a>
  </nav>

  <!-- MỤC 1 -->
  <section id="muc1">
    <h2>1. Tổng quan 2 bộ dữ liệu sử dụng</h2>
    <table>
      <thead>
        <tr><th>Bộ dữ liệu</th><th>Phạm vi &amp; quy mô</th><th>Cột / Tần suất</th><th>Thiếu</th><th>Dùng cho</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><code>a10.csv</code> (Monthly Retail Sales)</td>
          <td>{m1['n_obs']} tháng ({m1['start_date']} → {m1['end_date']})</td>
          <td><code>date</code>, <code>value</code> ({escape(m1['freq'])})</td>
          <td>{m1['missing_count']}</td>
          <td>Bài 1 → Bài 5 (EDA, ADF, Sai phân, ACF/PACF, ARIMA)</td>
        </tr>
        <tr>
          <td><code>{escape(ds6['file_name'])}</code> (AirPassengers)</td>
          <td>{ds6['n_obs']} tháng ({ds6['start_date']} → {ds6['end_date']})</td>
          <td><code>Month</code>, <code>Passengers</code> (MS, s = {ds6['seasonal_period']})</td>
          <td>0</td>
          <td>Bài 6 Nâng cao (SARIMA 7 bước &amp; so sánh ARIMA)</td>
        </tr>
      </tbody>
    </table>
  </section>

  <!-- MỤC 2 -->
  <section id="muc2">
    <h2>2. Bài 1: Khám phá dữ liệu EDA (<code>a10.csv</code>)</h2>
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Min / Max</div><div class="val">{m1['min_val']} / {m1['max_val']}</div></div>
      <div class="kpi"><div class="label">TB ± ĐLC</div><div class="val">{m1['mean_val']} ± {m1['std_val']}</div></div>
      <div class="kpi"><div class="label">TB {m1['first_full_year']} → {m1['last_full_year']}</div><div class="val">{m1['mean_first_full_year']} → {m1['mean_last_full_year']} ({m1['growth_ratio']}×)</div></div>
      <div class="kpi"><div class="label">Rolling Mean (12T)</div><div class="val">{m1['rolling_mean_start']} → {m1['rolling_mean_end']}</div></div>
      <div class="kpi"><div class="label">Rolling Std (12T)</div><div class="val">{m1['rolling_std_start']} → {m1['rolling_std_end']}</div></div>
      <div class="kpi"><div class="label">Cao điểm / Đáy TB</div><div class="val">T{m1['peak_month']} ({m1['peak_month_avg']}) / T{m1['trough_month']} ({m1['trough_month_avg']})</div></div>
    </div>

    <h3>Xem trước dữ liệu sau khi đặt <code>date</code> làm index (<code>head(5)</code>, <code>info()</code> và <code>describe()</code>)</h3>
    <pre>{escape(m1['head_text'])}

--- df.info() ---
{escape(m1['info_text'])}

--- df.describe() ---
{escape(m1['describe_text'])}</pre>

    {_img_block(b1['images']['raw_series'], "Hình 1. Chuỗi gốc a10.csv kèm Rolling Mean và Rolling Std 12 tháng")}

    <div class="note-box">
      <strong>Trả lời 3 câu hỏi Bài 1:</strong>
      <ul>
        <li><strong>Xu hướng:</strong> Tăng dài hạn rất rõ (gấp <strong>{m1['growth_ratio']}×</strong> giai đoạn {m1['first_full_year']}–{m1['last_full_year']}, độ dốc ≈ +{m1['linear_slope_per_month']}/tháng).</li>
        <li><strong>Mùa vụ:</strong> Chu kỳ 12 tháng rất mạnh — đỉnh nhọn vào <strong>Tháng {m1['peak_month']}</strong>, rơi sâu vào <strong>Tháng {m1['trough_month']}</strong>; biên độ năm phình từ <strong>{m1['amp_first_full_year']}</strong> lên <strong>{m1['amp_last_full_year']}</strong> (mùa vụ nhân).</li>
        <li><strong>Khả năng dừng:</strong> <strong>Không dừng</strong> vì cả Rolling Mean lẫn Rolling Std đều tăng mạnh theo thời gian.</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 3 -->
  <section id="muc3">
    <h2>3. Bài 2: Kiểm định ADF trên chuỗi gốc (<code>a10.csv</code>)</h2>
    <table>
      <thead>
        <tr><th>ADF Statistic</th><th>p-value</th><th>Lag sử dụng</th><th>Critical 1%</th><th>Critical 5%</th><th>Critical 10%</th><th>Kết luận</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>{b2['adf_stat']:.4f}</strong></td>
          <td><strong>{_fmt_p(b2['p_value'])}</strong></td>
          <td>{b2['used_lag']} (n = {b2['n_obs_adf']})</td>
          <td>{b2['critical_values']['1%']:.4f}</td>
          <td>{b2['critical_values']['5%']:.4f}</td>
          <td>{b2['critical_values']['10%']:.4f}</td>
          <td><strong>{escape(b2['verdict'])}</strong></td>
        </tr>
      </tbody>
    </table>

    <div class="note-box">
      <strong>Trả lời 3 câu hỏi Bài 2:</strong>
      <ul>
        <li><strong>H<sub>0</sub> của ADF:</strong> {escape(b2['answers']['h0'])}</li>
        <li><strong>Ý nghĩa p-value:</strong> {escape(b2['answers']['p_value_meaning'])}</li>
        <li><strong>Kết luận tính dừng:</strong> {escape(b2['answers']['conclusion'])}</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 4 -->
  <section id="muc4">
    <h2>4. Bài 3: Sai phân bậc 1 &amp; kiểm định ADF lần 2 (<code>a10.csv</code>)</h2>
    <table>
      <thead>
        <tr><th>Chuỗi kiểm định</th><th>ADF Statistic</th><th>p-value</th><th>Critical 5%</th><th>Kết luận (α = 0.05)</th></tr>
      </thead>
      <tbody>
        <tr><td>Chuỗi gốc <code>y</code></td><td>{b3['adf_raw']['adf_stat']:.4f}</td><td>{_fmt_p(b3['adf_raw']['p_value'])}</td><td>{b3['adf_raw']['crit_5']:.4f}</td><td>Không dừng</td></tr>
        <tr><td>Sai phân bậc 1 <code>y.diff(1)</code></td><td>{b3['adf_diff1']['adf_stat']:.4f}</td><td>{_fmt_p(b3['adf_diff1']['p_value'])}</td><td>{b3['adf_diff1']['crit_5']:.4f}</td><td>Chưa dừng ở 5% (biên độ phình)</td></tr>
        <tr class="highlight"><td><strong>Log + sai phân bậc 1 <code>log(y).diff(1)</code></strong></td><td><strong>{b3['adf_log_diff1']['adf_stat']:.4f}</strong></td><td><strong>{_fmt_p(b3['adf_log_diff1']['p_value'])}</strong></td><td>{b3['adf_log_diff1']['crit_5']:.4f}</td><td><strong>Đã dừng → chọn d = {b3['selected_d']}</strong></td></tr>
      </tbody>
    </table>

    {_img_block(b3['images']['diff1'], "Hình 2. So sánh a10 sau sai phân bậc 1 trên y gốc (trên) và sau log(y).diff(1) (dưới)")}

    <div class="note-box">
      <strong>Trả lời 2 câu hỏi Bài 3:</strong>
      <ul>
        <li><strong>Sau sai phân đã dừng chưa?</strong> {escape(b3['answers']['stationary_after_diff'])}</li>
        <li><strong>Giá trị d trong ARIMA:</strong> <strong>d = {b3['selected_d']}</strong> trên chuỗi <code>{escape(b3['series_used'])}</code>.</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 5 -->
  <section id="muc5">
    <h2>5. Bài 4: Phân tích ACF &amp; PACF chuỗi đã dừng (<code>log(a10).diff(1)</code>)</h2>
    {_img_block(b4['image'], "Hình 3. Biểu đồ ACF và PACF của chuỗi đã dừng log(a10).diff(1) đến 36 lags (CI 95%)")}
    {_html_lag_details(lag_tables['bai4'], has_pacf=True, summary_label="Xem bảng số liệu chi tiết đủ 36 lag (Bài 4 — ACF & PACF)")}

    <div class="note-box">
      <strong>Trả lời 3 câu hỏi Bài 4:</strong>
      <ul>
        <li><strong>ACF cắt cụt ở lag nào?</strong> Vùng lag ngắn cắt cụt ngay sau <strong>lag 1</strong> (<code>{b4_map[1]['acf']:+.4f}</code>, các lag 2–10 lọt trong dải ±{b4['ci_95']:.4f}) ➔ gợi ý <code>q = 1</code>. Ngoài ra vẫn nổi đỉnh mùa vụ rất mạnh tại <code>lag 12 ({b4_map[12]['acf']:+.4f})</code>, <code>lag 24 ({b4_map[24]['acf']:+.4f})</code>, <code>lag 36 ({b4_map[36]['acf']:+.4f})</code>.</li>
        <li><strong>PACF cắt cụt ở lag nào?</strong> Vùng lag ngắn nổi bật tại <code>{escape(b4_sig_pacf_small)}</code> (mạnh nhất ở lag 1 và lag 2) ➔ gợi ý <code>p = 1</code> hoặc <code>p = 2</code>.</li>
        <li><strong>Đề xuất mô hình ARIMA(p, d, q):</strong> <strong><code>ARIMA(1, 1, 1)</code></strong> và <strong><code>ARIMA(2, 1, 1)</code></strong> trên chuỗi <code>log(y)</code> (kèm khuyến nghị nâng lên SARIMA chu kỳ <code>s = 12</code> do còn mùa vụ mạnh).</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 6 -->
  <section id="muc6">
    <h2>6. Bài 5: Thiết lập ARIMA, Chẩn đoán phần dư &amp; Dự báo (<code>a10.csv</code>)</h2>
    <p>Chia theo thứ tự thời gian (không shuffle): <strong>Train 80% = {sp5['train_size']} tháng</strong> (<code>{sp5['train_range']}</code>), <strong>Test 20% = {sp5['test_size']} tháng</strong> (<code>{sp5['test_range']}</code>). Fit trên <code>log(y)</code> và quy đổi <code>exp()</code> về thang gốc để đánh giá.</p>

    <table>
      <thead>
        <tr><th>Mô hình (trên <code>log(y)</code>)</th><th>Hội tụ</th><th>AIC</th><th>BIC</th><th>MAE</th><th>RMSE</th><th>MAPE</th></tr>
      </thead>
      <tbody>
        {b5_model_rows}
      </tbody>
    </table>

    {_img_block(b5['images']['residuals'], f"Hình 4. Chẩn đoán phần dư {best5['model']} theo thời gian và ACF phần dư (36 lags)")}
    {_html_lag_details(lag_tables['bai5_resid'], has_pacf=False, summary_label="Xem bảng số liệu chi tiết đủ 36 lag (Bài 5 — ACF phần dư ARIMA)")}

    {_img_block(b5['images']['forecast'], f"Hình 5. Dự báo {best5['model']} trên tập Test a10 (Train / Test thực tế / Forecast + CI 95%)")}

    <div class="note-box">
      <strong>Trả lời đủ 9 câu hỏi Bài 5:</strong>
      <ol>
        {q5_html}
      </ol>
    </div>
  </section>

  <!-- MỤC 7 -->
  <section id="muc7">
    <h2>7. Bài 6 (Nâng cao): Mô hình SARIMA trên <code>AirPassengers</code> &amp; so sánh ARIMA</h2>
    <p>Thực hiện đủ 7 bước trên <code>{escape(ds6['file_name'])}</code> (<strong>Train 80% = {sp6['train_size']} tháng</strong> <code>{sp6['train_range']}</code>, <strong>Test 20% = {sp6['test_size']} tháng</strong> <code>{sp6['test_range']}</code>, chu kỳ <code>s = 12</code>).</p>

    <h3>7.1. Kiểm định ADF và sai phân thường + mùa vụ (<code>d = 1, D = 1, s = 12</code>)</h3>
    <table>
      <thead>
        <tr><th>Chuỗi kiểm định</th><th>ADF Statistic</th><th>p-value</th><th>Critical 5%</th><th>Kết luận</th></tr>
      </thead>
      <tbody>
        <tr><td>Chuỗi gốc <code>AirPassengers</code></td><td>{adf6['raw']['stat']:.4f}</td><td>{_fmt_p(adf6['raw']['p_value'])}</td><td>{adf6['raw']['crit_5']:.4f}</td><td>Không dừng</td></tr>
        <tr><td>Sai phân thường <code>d = 1</code></td><td>{adf6['diff1']['stat']:.4f}</td><td>{_fmt_p(adf6['diff1']['p_value'])}</td><td>{adf6['diff1']['crit_5']:.4f}</td><td>Chưa dừng ở 5%</td></tr>
        <tr class="highlight"><td><strong>Sai phân thường + mùa vụ <code>d = 1, D = 1, s = 12</code></strong></td><td><strong>{adf6['diff_both']['stat']:.4f}</strong></td><td><strong>{_fmt_p(adf6['diff_both']['p_value'])}</strong></td><td>{adf6['diff_both']['crit_5']:.4f}</td><td><strong>Dừng mạnh</strong></td></tr>
      </tbody>
    </table>

    {_img_block(b6['images']['raw_and_diff'], "Hình 6. AirPassengers gốc, sau sai phân thường d=1 và sau sai phân d=1, D=1, s=12")}
    {_img_block(b6['images']['acf_pacf_diff'], "Hình 7. Biểu đồ ACF và PACF của AirPassengers sau sai phân (d=1, D=1, s=12)")}
    {_html_lag_details(lag_tables['bai6_diff'], has_pacf=True, summary_label="Xem bảng số liệu chi tiết đủ 36 lag (Bài 6 — ACF & PACF sau sai phân)")}

    <h3>7.2. Đối chiếu các ứng viên SARIMA và ARIMA cơ sở</h3>
    <table>
      <thead>
        <tr><th>Mô hình (thang gốc <code>Passengers</code>)</th><th>Hội tụ</th><th>AIC</th><th>BIC</th><th>MAE</th><th>RMSE</th><th>MAPE</th></tr>
      </thead>
      <tbody>
        {b6_model_rows}
      </tbody>
    </table>

    {_img_block(b6['images']['sarima_vs_arima'], f"Hình 8. So sánh dự báo {best6['model']} vs {ar6['model']} trên tập Test và chẩn đoán phần dư SARIMA")}
    {_html_lag_details(lag_tables['bai6_resid'], has_pacf=False, summary_label="Xem bảng số liệu chi tiết đủ 24 lag (Bài 6 — ACF phần dư SARIMA)")}

    <div class="note-box">
      <strong>Kết luận Bài 6 (SARIMA nâng cao):</strong>
      <ul>
        <li><strong>Tính dừng:</strong> {escape(b6['conclusion']['stationarity'])}</li>
        <li><strong>Chọn tham số (p, q, P, Q):</strong> {escape(b6['conclusion']['model_selection'])}</li>
        <li><strong>Chẩn đoán phần dư SARIMA:</strong> mean = <code>{rd6['mean']:+.4f}</code>, chỉ <strong>{rd6['sig_count']}/24</strong> lag vượt CI 95% (±{rd6['ci_95']:.4f}), Ljung-Box <code>p(12) = {_fmt_p(rd6['lb_p12'])}</code>, <code>p(24) = {_fmt_p(rd6['lb_p24'])}</code> (&gt; 0.05) ➔ <strong>đạt White Noise</strong>.</li>
        <li><strong>So sánh SARIMA vs ARIMA:</strong> {escape(b6['conclusion']['sarima_vs_arima'])} <em>(sai lệch lớn nhất của SARIMA là {cmp6['max_err_val']} hành khách tại {cmp6['max_err_date']})</em>.</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 8 -->
  <section id="muc8">
    <h2>8. Kết luận tổng hợp Lab 2</h2>
    <div class="verdict-box">
      <ul>
        <li><strong>Kiểm định tính dừng &amp; biến đổi dữ liệu:</strong> Cả <code>a10.csv</code> lẫn <code>AirPassengers</code> đều không dừng ở trạng thái gốc; với chuỗi có phương sai phình theo thời gian (<code>a10</code>), cần kết hợp <code>log(y)</code> trước khi lấy sai phân <code>d = 1</code>; với chuỗi có mùa vụ rõ (<code>AirPassengers</code>), cần kết hợp sai phân thường <code>d = 1</code> và sai phân mùa vụ <code>D = 1, s = 12</code>.</li>
        <li><strong>Giới hạn của ARIMA thuần trên chuỗi có mùa vụ:</strong> Trên <code>a10.csv</code>, <code>{best5['model']}</code> có phần dư vẫn chứa đỉnh mùa vụ rất mạnh tại lag 12, 24, 36 (Ljung-Box <code>p = {_fmt_p(rd5['lb_p12'])}</code>) nên đường dự báo đi ngang (<code>MAPE = {best5['mape']}%</code>).</li>
        <li><strong>Hiệu quả vượt trội của SARIMA:</strong> Trên <code>AirPassengers</code>, <code>{best6['model']}</code> đưa phần dư về White Noise (Ljung-Box <code>p &gt; 0.05</code>) và giảm <strong>{cmp6['mae_improve_pct']}% MAE</strong>, <strong>{cmp6['rmse_improve_pct']}% RMSE</strong> so với <code>{ar6['model']}</code> (<code>MAPE</code> từ {ar6['mape']}% xuống <strong>{best6['mape']}%</strong>).</li>
        <li><strong>Tài liệu tra cứu kèm theo:</strong> Toàn bộ bảng số liệu từng lag cho mọi biểu đồ ACF/PACF được xuất riêng tại <code>lab2/docs/report/{escape(md_path.name)}</code> và có thể mở trực tiếp ngay dưới từng hình trong báo cáo này.</li>
      </ul>
    </div>
  </section>

  <footer>
    Báo cáo tự động tổng hợp bởi <code>lab2/scripts/bai7_report.py</code> từ 6 module <code>bai1..bai6</code> — Nhúng trực tiếp 8 ảnh PNG dạng Base64.
  </footer>
</div>
</body>
</html>
"""

    html_path.write_text(html_content, encoding="utf-8")
    if logger is not None:
        logger.info(
            "Bài 7 hoàn thành: HTML=%s (%.1f KB) | MD=%s (%.1f KB)",
            html_path,
            html_path.stat().st_size / 1024,
            md_path,
            md_path.stat().st_size / 1024,
        )
    return {"html": html_path, "acf_pacf_md": md_path}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))

    from contextlib import redirect_stdout
    from io import StringIO

    import bai1_eda
    import bai2_adf
    import bai3_diff_adf
    import bai4_acf_pacf
    import bai5_arima
    import bai6_sarima

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b1 = bai1_eda.run()
        b2 = bai2_adf.run()
        b3 = bai3_diff_adf.run()
        with redirect_stdout(StringIO()):
            b4 = bai4_acf_pacf.run()
        b5 = bai5_arima.run()
        b6 = bai6_sarima.run()

    out = run({"bai1": b1, "bai2": b2, "bai3": b3, "bai4": b4, "bai5": b5, "bai6": b6})
    print(f"Đã xuất HTML: {out['html']} ({out['html'].stat().st_size / 1024:.1f} KB)")
    print(f"Đã xuất MD  : {out['acf_pacf_md']} ({out['acf_pacf_md'].stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
