"""Bài tập 6 (Chương 2): Tổng hợp kết quả Bài 1–5 thành báo cáo HTML 7 mục và bảng ACF/PACF (.md)."""

import base64
from datetime import datetime
from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB1_DIR = SCRIPTS_DIR.parent
DEFAULT_DATA_PATH = LAB1_DIR / "data" / "raw" / "AirPassengers.csv"
DEFAULT_REPORT_PATH = LAB1_DIR / "docs" / "report" / "bao_cao_lab1.html"


def _img_block(img_path: str | Path, caption: str) -> str:
    """Đọc tệp ảnh PNG, mã hóa Base64 và tạo thẻ <figure> nhúng trực tiếp vào HTML."""
    b64 = base64.b64encode(Path(img_path).read_bytes()).decode("ascii")
    return (
        '<figure class="chart">'
        f'<img src="data:image/png;base64,{b64}" alt="{escape(caption)}">'
        f"<figcaption>{escape(caption)}</figcaption>"
        "</figure>"
    )


def _fmt_dates(dates: list[str]) -> str:
    return ", ".join(dates) if dates else "Không phát hiện (0 điểm)"


def _fmt_p(p_val: float) -> str:
    return f"{p_val:.2e}" if p_val < 0.0001 else f"{p_val:.4f}"


def _load_ap_series(data_path: Path) -> pd.Series:
    df = pd.read_csv(data_path)
    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m", errors="raise")
    df = df.sort_values("Month").set_index("Month")
    return pd.to_numeric(df["#Passengers"], errors="raise").asfreq("MS").astype(float)


def _build_acf_pacf_tables(data_path: Path, b1: dict, b2: dict) -> dict:
    """Tính đủ bảng từng lag khớp đúng công thức Bài 1, Bài 2 và Bài 3 của Lab 1."""
    series = _load_ap_series(data_path)

    # 1. Bài 1: AirPassengers ACF (Bartlett 95%) & PACF (ywm, cố định 95%), 40 lags
    lags1 = int(b1["lags"])
    acf1, acf1_ci = acf(series, nlags=lags1, alpha=0.05, result_object=False)
    pacf1, pacf1_ci = pacf(series, nlags=lags1, alpha=0.05, method="ywm")
    acf1_band = acf1_ci[:, 1] - acf1
    pacf1_band = pacf1_ci[:, 1] - pacf1
    b1_rows = [
        {
            "lag": k,
            "acf": round(float(acf1[k]), 4),
            "acf_ci": round(float(acf1_band[k]), 4),
            "acf_sig": abs(float(acf1[k])) > float(acf1_band[k]),
            "pacf": round(float(pacf1[k]), 4),
            "pacf_ci": round(float(pacf1_band[k]), 4),
            "pacf_sig": abs(float(pacf1[k])) > float(pacf1_band[k]),
        }
        for k in range(1, lags1 + 1)
    ]

    # 2. Bài 2: White Noise (1.000 điểm, seed=42) vs AirPassengers (144 tháng), ngưỡng cố định 95%
    lags2 = int(b2["lags"])
    n_wn = int(b2["n_points"])
    wn = np.random.default_rng(int(b2["seed"])).normal(0.0, 1.0, size=n_wn)
    wn_acf = acf(wn, nlags=lags2, fft=True)
    ap_acf = acf(series.values, nlags=lags2, fft=True)
    wn_bound = float(1.96 / np.sqrt(n_wn))
    ap_bound = float(1.96 / np.sqrt(len(series)))
    b2_rows = [
        {
            "lag": k,
            "wn_acf": round(float(wn_acf[k]), 4),
            "wn_sig": abs(float(wn_acf[k])) > wn_bound,
            "ap_acf": round(float(ap_acf[k]), 4),
            "ap_sig": abs(float(ap_acf[k])) > ap_bound,
        }
        for k in range(1, lags2 + 1)
    ]

    # 3. Bài 3: ACF phần dư Classical Multiplicative (period=12), 36 lags, ngưỡng cố định 95%
    lags3 = 36
    resid = seasonal_decompose(series, model="multiplicative", period=12).resid.dropna()
    r_acf = acf(resid, nlags=lags3, fft=False)
    r_bound = float(1.96 / np.sqrt(len(resid)))
    b3_rows = [
        {
            "lag": k,
            "acf": round(float(r_acf[k]), 4),
            "sig": abs(float(r_acf[k])) > r_bound,
        }
        for k in range(1, lags3 + 1)
    ]

    return {
        "bai1": {
            "n": len(series),
            "lags": lags1,
            "pacf_ci": round(float(pacf1_band[1]), 4),
            "rows": b1_rows,
        },
        "bai2": {
            "n_wn": n_wn,
            "n_ap": len(series),
            "lags": lags2,
            "wn_ci": round(wn_bound, 4),
            "ap_ci": round(ap_bound, 4),
            "rows": b2_rows,
        },
        "bai3": {
            "n": len(resid),
            "lags": lags3,
            "ci": round(r_bound, 4),
            "rows": b3_rows,
        },
    }


def _write_acf_pacf_markdown(tables: dict, md_path: Path, generated_at: str) -> Path:
    """Ghi tệp acf_pacf_values.md chứa bảng số liệu đủ từng lag của Bài 1, Bài 2 và Bài 3."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    t1, t2, t3 = tables["bai1"], tables["bai2"], tables["bai3"]

    lines = [
        "# Bảng số liệu chi tiết ACF & PACF — Lab 1 (`AirPassengers`)",
        "",
        f"*Tự động xuất bởi `lab1/scripts/bai6_report.py` lúc `{generated_at}`. "
        "Tất cả giá trị dùng cùng công thức với biểu đồ trong `bao_cao_lab1.html`.*",
        "",
        f"## Bài 1 — ACF (Bartlett 95%) & PACF (`ywm`, ±{t1['pacf_ci']:.4f}) trên `AirPassengers` (n = {t1['n']}, {t1['lags']} lags)",
        "",
        "| Lag | ACF | Ngưỡng Bartlett 95% | Vượt 95% (ACF) | PACF | Vượt 95% (PACF) |",
        "|---:|---:|---:|:---:|---:|:---:|",
    ]
    for r in t1["rows"]:
        lines.append(
            f"| {r['lag']} | {r['acf']:+.4f} | ±{r['acf_ci']:.4f} | "
            f"{'**Có**' if r['acf_sig'] else 'Không'} | {r['pacf']:+.4f} | "
            f"{'**Có**' if r['pacf_sig'] else 'Không'} |"
        )

    lines += [
        "",
        f"## Bài 2 — So sánh ACF cố định 95%: White Noise (n = {t2['n_wn']}, ±{t2['wn_ci']:.4f}) vs AirPassengers (n = {t2['n_ap']}, ±{t2['ap_ci']:.4f})",
        "",
        "| Lag | ACF White Noise | Vượt 95% (WN) | ACF AirPassengers | Vượt 95% (AP) |",
        "|---:|---:|:---:|---:|:---:|",
    ]
    for r in t2["rows"]:
        lines.append(
            f"| {r['lag']} | {r['wn_acf']:+.4f} | {'**Có**' if r['wn_sig'] else 'Không'} | "
            f"{r['ap_acf']:+.4f} | {'**Có**' if r['ap_sig'] else 'Không'} |"
        )

    lines += [
        "",
        f"## Bài 3 — ACF phần dư Residual Classical Multiplicative (n = {t3['n']}, ngưỡng cố định ±{t3['ci']:.4f}, {t3['lags']} lags)",
        "",
        "| Lag | ACF Residual | Vượt 95% |",
        "|---:|---:|:---:|",
    ]
    for r in t3["rows"]:
        lines.append(f"| {r['lag']} | {r['acf']:+.4f} | {'**Có**' if r['sig'] else 'Không'} |")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def _html_details_b1(t1: dict) -> str:
    rows = "".join(
        f"<tr><td>Lag {r['lag']}</td><td>{r['acf']:+.4f}</td><td>±{r['acf_ci']:.4f}</td>"
        f"<td>{'<strong>Có</strong>' if r['acf_sig'] else 'Không'}</td>"
        f"<td>{r['pacf']:+.4f}</td><td>{'<strong>Có</strong>' if r['pacf_sig'] else 'Không'}</td></tr>"
        for r in t1["rows"]
    )
    return (
        '<details class="lag-details">'
        f"<summary>Xem bảng số liệu chi tiết đủ {t1['lags']} lag (Bài 1 — ACF Bartlett &amp; PACF ±{t1['pacf_ci']:.4f})</summary>"
        '<table class="compact-table"><thead><tr>'
        "<th>Lag</th><th>ACF</th><th>Ngưỡng Bartlett</th><th>Vượt (ACF)</th><th>PACF</th><th>Vượt (PACF)</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></details>"
    )


def _html_details_b2(t2: dict) -> str:
    rows = "".join(
        f"<tr><td>Lag {r['lag']}</td><td>{r['wn_acf']:+.4f}</td>"
        f"<td>{'<strong>Có</strong>' if r['wn_sig'] else 'Không'}</td>"
        f"<td>{r['ap_acf']:+.4f}</td>"
        f"<td>{'<strong>Có</strong>' if r['ap_sig'] else 'Không'}</td></tr>"
        for r in t2["rows"]
    )
    return (
        '<details class="lag-details">'
        f"<summary>Xem bảng số liệu chi tiết đủ {t2['lags']} lag (Bài 2 — White Noise ±{t2['wn_ci']:.4f} vs AirPassengers ±{t2['ap_ci']:.4f})</summary>"
        '<table class="compact-table"><thead><tr>'
        "<th>Lag</th><th>ACF White Noise</th><th>Vượt (WN)</th><th>ACF AirPassengers</th><th>Vượt (AP)</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></details>"
    )


def _html_details_b3(t3: dict) -> str:
    rows = "".join(
        f"<tr><td>Lag {r['lag']}</td><td>{r['acf']:+.4f}</td>"
        f"<td>{'<strong>Có</strong>' if r['sig'] else 'Không'}</td></tr>"
        for r in t3["rows"]
    )
    return (
        '<details class="lag-details">'
        f"<summary>Xem bảng số liệu chi tiết đủ {t3['lags']} lag (Bài 3 — ACF phần dư, ngưỡng cố định ±{t3['ci']:.4f})</summary>"
        '<table class="compact-table"><thead><tr>'
        "<th>Lag</th><th>ACF Residual</th><th>Vượt 95%</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></details>"
    )


def run(
    results: dict,
    output_html: Path = DEFAULT_REPORT_PATH,
    output_md: Path | None = None,
    data_path: Path = DEFAULT_DATA_PATH,
    logger=None,
) -> Path:
    """Dựng báo cáo HTML 7 mục (gọn, kèm <details>) và xuất acf_pacf_values.md."""
    output_path = Path(output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    md_path = Path(output_md) if output_md is not None else output_path.parent / "acf_pacf_values.md"

    b1 = results["bai1"]
    b2 = results["bai2"]
    b3 = results["bai3"]
    b4 = results["bai4"]
    b5 = results["bai5"]

    ds = b1["dataset"]
    wn = b2["white_noise"]
    ap2 = b2["air_passengers"]
    m4 = b4["missing"]
    o_raw = b4["outliers_raw"]
    o_sim = b4["outliers_simulated"]
    m5 = b5["metrics"]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    raw_missing_total = sum(ds["missing_raw"].values())

    lag_tables = _build_acf_pacf_tables(Path(data_path), b1, b2)
    _write_acf_pacf_markdown(lag_tables, md_path, generated_at)

    # Bảng tóm tắt lag tiêu biểu (Bài 1)
    acf_pacf_rows = "".join(
        f"<tr><td>Lag {k}</td><td>{b1['acf_key'][k]:.4f}</td><td>{b1['pacf_key'][k]:.4f}</td></tr>"
        for k in b1["acf_key"]
    )
    top_pacf_str = ", ".join(f"lag {lag} ({val:+.4f})" for lag, val in b1["top_pacf_lags"][:4])

    # Bài 2
    b2_lags = b2["lags"]
    wn_lb = wn["ljung_box"][b2_lags]
    ap_lb = ap2["ljung_box"][b2_lags]
    wn_in_pct = round(wn["in_band_count"] / b2_lags * 100, 1)

    # Bài 3
    b3_lags = 36
    if b3["n_sig_lags"] == 0 and b3["lb_p12"] > 0.05 and b3["lb_p24"] > 0.05:
        resid_verdict = (
            f"Dao động quanh 1.0 (<code>mean = {b3['resid_mean']:.4f}</code>, <code>std = {b3['resid_std']:.4f}</code>), "
            f"0/{b3_lags} lag vượt ngưỡng và Ljung-Box p &gt; 0.05 ➔ <strong>giống White Noise</strong>."
        )
    else:
        resid_verdict = (
            f"Dao động quanh 1.0 (<code>mean = {b3['resid_mean']:.4f}</code>, <code>std = {b3['resid_std']:.4f}</code>), "
            f"nhưng còn <strong>{b3['n_sig_lags']}/{b3_lags} lag</strong> vượt ngưỡng ±{b3['ci_95']:.4f} và "
            f"Ljung-Box <code>p(12) = {_fmt_p(b3['lb_p12'])}</code>, <code>p(24) = {_fmt_p(b3['lb_p24'])}</code> "
            "➔ <strong>chưa hoàn toàn giống White Noise</strong> do Classical cố định hệ số mùa vụ qua mọi năm."
        )

    # Bài 4: Missing & Spike
    missing_rows_html = "".join(
        f"<tr><td>{r['date']}</td><td>{r['actual']:.2f}</td><td>{r['ffill']:.2f}</td><td>{r['interp']:.2f}</td></tr>"
        for r in m4["comparison_rows"]
    )
    mae_drop_pct = round((1.0 - m4["interp_mae"] / m4["ffill_mae"]) * 100, 1)
    spike_rows_html = "".join(
        f"<tr><td>{r['date']}</td><td>{r['actual']:.2f}</td><td>{r['spiked']:.2f}</td><td>{r['cleaned']:.2f}</td></tr>"
        for r in o_sim["injected"]
    )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Báo cáo Lab 1 — Khám phá đặc tính dữ liệu chuỗi thời gian (AirPassengers)</title>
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
    <h1>BÁO CÁO LAB 1 — KHÁM PHÁ ĐẶC TÍNH DỮ LIỆU CHUỖI THỜI GIAN</h1>
    <p>Môn: Phân tích dữ liệu chuỗi thời gian và Dự báo · Bộ dữ liệu: <code>{escape(ds['file_name'])}</code> · Xuất lúc: {generated_at}</p>
  </header>

  <nav class="toc">
    <strong>Mục lục:</strong>
    <a href="#muc1">1. Mô tả dataset</a>
    <a href="#muc2">2. ACF / PACF</a>
    <a href="#muc3">3. White Noise</a>
    <a href="#muc4">4. Phân rã chuỗi</a>
    <a href="#muc5">5. Chất lượng dữ liệu</a>
    <a href="#muc6">6. Trực quan hóa</a>
    <a href="#muc7">7. Kết luận dự báo</a>
  </nav>

  <!-- MỤC 1 -->
  <section id="muc1">
    <h2>1. Mô tả bộ dữ liệu (Dataset)</h2>
    <p><code>{escape(ds['file_name'])}</code> gồm <strong>{ds['count']} tháng</strong> (<code>{ds['start_date']} → {ds['end_date']}</code>, tần suất <code>{escape(ds['freq'])}</code>), 2 cột <code>{escape(', '.join(ds['columns']))}</code>, dữ liệu gốc sạch (<code>{raw_missing_total}</code> thiếu), tăng từ đáy <strong>{ds['min']}</strong> ({ds['min_date']}) lên đỉnh <strong>{ds['max']}</strong> ({ds['max_date']}).</p>

    <div class="kpi-grid">
      <div class="kpi"><div class="label">Số quan sát</div><div class="val">{ds['count']} tháng</div></div>
      <div class="kpi"><div class="label">Thời gian</div><div class="val">{ds['start_date']} → {ds['end_date']}</div></div>
      <div class="kpi"><div class="label">Trung bình ± ĐLC</div><div class="val">{ds['mean']} ± {ds['std']}</div></div>
      <div class="kpi"><div class="label">Q1 / Trung vị / Q3</div><div class="val">{ds['q1']} / {ds['median']} / {ds['q3']}</div></div>
      <div class="kpi"><div class="label">Min / Max</div><div class="val">{ds['min']} / {ds['max']}</div></div>
      <div class="kpi"><div class="label">Thiếu dữ liệu gốc</div><div class="val">{raw_missing_total} (0%)</div></div>
    </div>

    <h3>Xem trước dữ liệu gốc (<code>head(5)</code>, <code>info()</code> và <code>describe()</code>)</h3>
    <pre>{escape(ds['head_text'])}

--- df.info() ---
{escape(ds['info_text'])}

--- df.describe() ---
{escape(ds['describe_text'])}</pre>

    {_img_block(b1['images']['raw_series'], "Hình 1. Chuỗi thời gian gốc AirPassengers (1949–1960)")}
  </section>

  <!-- MỤC 2 -->
  <section id="muc2">
    <h2>2. Kiểm tra ACF và PACF (Bài tập 1)</h2>
    {_img_block(b1['images']['acf_pacf'], f"Hình 2. Biểu đồ ACF (Bartlett 95%) và PACF (±{b1['pacf_ci_bound']}) đến {b1['lags']} lags")}

    <table>
      <thead>
        <tr><th>Độ trễ tiêu biểu</th><th>ACF</th><th>PACF</th></tr>
      </thead>
      <tbody>
        {acf_pacf_rows}
      </tbody>
    </table>
    {_html_details_b1(lag_tables['bai1'])}

    <div class="note-box">
      <strong>Kết luận Bài tập 1:</strong>
      <ul>
        <li><strong>Tự tương quan:</strong> Rất mạnh — <code>ACF(1) = {b1['acf_key']['1']:.4f}</code>, có <strong>{b1['acf_sig_count']}/{b1['lags']}</strong> lag ACF (Bartlett) và <strong>{b1['pacf_sig_count']}/{b1['lags']}</strong> lag PACF vượt ngưỡng 95%.</li>
        <li><strong>Xu hướng &amp; mùa vụ:</strong> ACF giảm rất chậm ➔ <strong>có Trend tăng, chuỗi không dừng</strong>; các đỉnh lặp tại <code>lag 12 ({b1['acf_key']['12']:.4f})</code>, <code>24 ({b1['acf_key']['24']:.4f})</code>, <code>36 ({b1['acf_key']['36']:.4f})</code> ➔ <strong>mùa vụ 12 tháng</strong>.</li>
        <li><strong>Lag quan trọng nhất:</strong> Theo <strong>PACF</strong> (±{b1['pacf_ci_bound']}), tác động trực tiếp mạnh nhất là <code>{escape(top_pacf_str)}</code>; kết hợp <strong>ACF</strong> là chu kỳ <code>lag 12</code>.</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 3 -->
  <section id="muc3">
    <h2>3. Kiểm tra White Noise và so sánh với AirPassengers (Bài tập 2)</h2>
    {_img_block(b2['images']['white_noise_vs_ap'], "Hình 3. So sánh chuỗi và ACF giữa White Noise (1.000 điểm) và AirPassengers")}

    <table>
      <thead>
        <tr><th>Tiêu chí so sánh</th><th>White Noise ({b2['n_points']} điểm, seed={b2['seed']})</th><th>AirPassengers ({ap2['n']} tháng)</th></tr>
      </thead>
      <tbody>
        <tr><td>Trung bình / Độ lệch chuẩn</td><td>{wn['mean']} / {wn['std']}</td><td>{ds['mean']} / {ds['std']}</td></tr>
        <tr><td>Ngưỡng tin cậy 95% cố định (±1.96/√N)</td><td>±{wn['ci_bound']}</td><td>±{ap2['ci_bound']}</td></tr>
        <tr><td>Số lag vượt ngưỡng 95% (1–{b2_lags})</td><td><strong>{wn['sig_count']}/{b2_lags}</strong> ({wn_in_pct}% trong dải)</td><td><strong>{ap2['sig_count']}/{b2_lags}</strong> vượt ngưỡng</td></tr>
        <tr><td>ACF(1) / ACF(12)</td><td>{wn['acf_key']['1']:.4f} / {wn['acf_key']['12']:.4f}</td><td>{ap2['acf_key']['1']:.4f} / {ap2['acf_key']['12']:.4f}</td></tr>
        <tr><td>Ljung-Box (lag {b2_lags})</td><td>Q = {wn_lb['stat']}, p = {_fmt_p(wn_lb['p_value'])}</td><td>Q = {ap_lb['stat']}, p = {_fmt_p(ap_lb['p_value'])}</td></tr>
      </tbody>
    </table>
    {_html_details_b2(lag_tables['bai2'])}

    <p><em>Ghi chú ngưỡng 95%:</em> Bài 1 dùng dải phễu Bartlett ({b1['acf_sig_count']}/{b1['lags']} lag vượt); Bài 2 kiểm định White Noise nên dùng ngưỡng cố định <code>±1.96/√N</code> ({ap2['sig_count']}/{b2_lags} lag của <code>AirPassengers</code> vượt).</p>

    <div class="note-box">
      <strong>5 dòng mô tả sự khác nhau giữa ACF của White Noise và AirPassengers:</strong>
      <ol>
        <li><strong>Mức tự tương quan:</strong> White Noise gần 0 ở mọi lag, còn <code>AirPassengers</code> rất cao (<code>ACF(1) = {ap2['acf_key']['1']:.4f}</code>).</li>
        <li><strong>Ngưỡng tin cậy 95%:</strong> White Noise chỉ có {wn['sig_count']}/{b2_lags} lag vượt ngẫu nhiên ({wn_in_pct}% trong dải), trong khi <code>AirPassengers</code> vượt cả {ap2['sig_count']}/{b2_lags} lag.</li>
        <li><strong>Xu hướng:</strong> White Noise dao động ngẫu nhiên quanh 0, còn <code>AirPassengers</code> giảm rất chậm theo lag ➔ có Trend, không dừng.</li>
        <li><strong>Mùa vụ:</strong> White Noise không có chu kỳ, còn <code>AirPassengers</code> lặp đỉnh rõ tại <code>lag 12, 24, 36</code> (chu kỳ 12 tháng).</li>
        <li><strong>Khả năng dự báo:</strong> Kiểm định Ljung-Box xác nhận White Noise không dự báo được (<code>p = {_fmt_p(wn_lb['p_value'])} &gt; 0.05</code>), còn <code>AirPassengers</code> có quy luật mạnh (<code>p &lt; 0.0001</code>).</li>
      </ol>
    </div>
  </section>

  <!-- MỤC 4 -->
  <section id="muc4">
    <h2>4. Phân rã chuỗi thời gian — Decomposition (Bài tập 3)</h2>
    <p>Áp dụng <strong>Classical Multiplicative</strong> (<em>Y<sub>t</sub> = T<sub>t</sub> × S<sub>t</sub> × R<sub>t</sub></em>, <code>period = 12</code>) vì biên độ mùa vụ phình mạnh từ <strong>{m5['amp_1949']}</strong> (1949) lên <strong>{m5['amp_1960']}</strong> (1960).</p>

    {_img_block(b3['images'][0], "Hình 4. Phân rã 4 thành phần: Observed, Trend, Seasonal, Residual (Classical Multiplicative)")}
    {_img_block(b3['images'][1], "Hình 5. Biểu đồ ACF của phần dư Residual (36 lags, ngưỡng cố định CI 95%)")}
    {_html_details_b3(lag_tables['bai3'])}

    <div class="note-box">
      <strong>Mô tả kết quả phân rã (Bài tập 3):</strong>
      <ul>
        <li><strong>Xu hướng (Trend):</strong> Tăng liên tục từ <strong>{b3['trend_start']}</strong> (1949-07) lên <strong>{b3['trend_end']}</strong> (1960-06), tổng tăng <strong>+{b3['trend_pct']}%</strong> <em>(mất 12 điểm biên do trung bình trượt 12 tháng)</em>.</li>
        <li><strong>Mùa vụ (Seasonal):</strong> Mạnh và ổn định theo chu kỳ 12 tháng — đỉnh <strong>Tháng {b3['peak_month']}</strong> (<code>{b3['peak_val']:.4f}</code>, +{(b3['peak_val'] - 1) * 100:.2f}%), đáy <strong>Tháng {b3['trough_month']}</strong> (<code>{b3['trough_val']:.4f}</code>, {(b3['trough_val'] - 1) * 100:.2f}%), biên độ <strong>{b3['seasonal_range_pct']}%</strong>.</li>
        <li><strong>Phần dư (Residual):</strong> {resid_verdict}</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 5 -->
  <section id="muc5">
    <h2>5. Vấn đề chất lượng dữ liệu (Bài tập 4)</h2>

    <h3>5.1. Kiểm tra và xử lý dữ liệu thiếu (Missing Values)</h3>
    <p>Dữ liệu gốc sạch (<code>isna().sum() = {m4['raw_missing_count']}</code>). Giả lập <strong>{m4['simulated_missing_count']} điểm <code>NaN</code></strong> (4 điểm lẻ + 1 đoạn 3 tháng <code>1953-08 → 1953-10</code>) để đối chiếu:</p>

    <table>
      <thead>
        <tr><th>Tháng bị che</th><th>Giá trị gốc</th><th>Forward-fill</th><th>Interpolation (time)</th></tr>
      </thead>
      <tbody>
        {missing_rows_html}
        <tr>
          <th>Sai số tổng hợp (MAE / RMSE)</th>
          <th>—</th>
          <th>{m4['ffill_mae']} / {m4['ffill_rmse']}</th>
          <th>{m4['interp_mae']} / {m4['interp_rmse']}</th>
        </tr>
      </tbody>
    </table>

    {_img_block(b4['images']['missing_handling'], "Hình 6. Trước và sau xử lý Missing Values: so sánh Forward-fill và Time Interpolation")}

    <p class="note-box"><strong>Nhận xét Missing:</strong> <strong>Time Interpolation</strong> giảm khoảng <strong>{mae_drop_pct}% MAE</strong> so với Forward-fill, vượt trội nhất ở đoạn thiếu 3 tháng liên tiếp nơi Forward-fill bị bẹt ngang theo bậc thang.</p>

    <h3>5.2. Phát hiện và xử lý điểm ngoại lai (Outliers)</h3>
    <table>
      <thead>
        <tr><th>Phương pháp</th><th>Ngưỡng</th><th>Trên dữ liệu gốc (144 tháng)</th><th>Trên bản sao 2 spike (×{o_sim['factor']})</th></tr>
      </thead>
      <tbody>
        <tr><td>Z-score (toàn chuỗi)</td><td>|z| &gt; 3.0</td><td>{o_raw['z_count']} điểm (max |z| = {o_raw['z_max_abs']})</td><td>{escape(_fmt_dates(o_sim['z_dates']))}</td></tr>
        <tr><td>IQR (toàn chuỗi)</td><td>[{o_raw['iqr_bounds'][0]}, {o_raw['iqr_bounds'][1]}]</td><td>{o_raw['iqr_count']} điểm</td><td>{escape(_fmt_dates(o_sim['iqr_dates']))}</td></tr>
        <tr><td><strong>Rolling mean/std (12T láng giềng)</strong></td><td>window = {b4['window']}, ±3·std</td><td><strong>{o_raw['roll_count']} điểm</strong></td><td><strong>{escape(_fmt_dates(o_sim['roll_dates']))}</strong></td></tr>
      </tbody>
    </table>

    <table>
      <thead>
        <tr><th>Tháng chèn spike (×{o_sim['factor']})</th><th>Giá trị gốc</th><th>Giá trị spike</th><th>Sau khôi phục (nội suy)</th></tr>
      </thead>
      <tbody>
        {spike_rows_html}
      </tbody>
    </table>

    {_img_block(b4['images']['outliers_before_after'], "Hình 7. Trước và sau xử lý Outliers bằng Rolling mean/std và nội suy thời gian")}

    <div class="note-box">
      <strong>Nhận xét Outliers:</strong>
      <ul>
        <li><strong>Dữ liệu gốc sạch:</strong> Cả 3 phương pháp đều ghi nhận <strong>0</strong> ngoại lai đột biến.</li>
        <li><strong>Ưu thế của Rolling cục bộ:</strong> Z-score và IQR toàn chuỗi bỏ sót cả 2 spike (0/2) do Trend tăng mạnh; chỉ <strong>Rolling 12 tháng láng giềng</strong> bắt đúng 2/2 và nội suy khôi phục về <code>MAE = {o_sim['cleaned_mae']}</code>.</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 6 -->
  <section id="muc6">
    <h2>6. Ý nghĩa trực quan hóa dữ liệu (Bài tập 5)</h2>

    <div class="kpi-grid">
      <div class="kpi"><div class="label">TB năm 1949 → 1960</div><div class="val">{m5['mean_1949']} → {m5['mean_1960']} ({m5['growth_ratio']}×)</div></div>
      <div class="kpi"><div class="label">Tăng trưởng kép (CAGR)</div><div class="val">{m5['cagr_pct']}% / năm</div></div>
      <div class="kpi"><div class="label">Rolling Mean (w=12)</div><div class="val">{m5['rolling_mean_start']} → {m5['rolling_mean_end']}</div></div>
      <div class="kpi"><div class="label">Rolling Std (w=12)</div><div class="val">{m5['rolling_std_start']} → {m5['rolling_std_end']}</div></div>
      <div class="kpi"><div class="label">Cao điểm / Thấp điểm</div><div class="val">T{m5['peak_month_1']}–T{m5['peak_month_2']} / T{m5['trough_month']}</div></div>
      <div class="kpi"><div class="label">Biên độ năm 1949 → 1960</div><div class="val">{m5['amp_1949']} → {m5['amp_1960']}</div></div>
    </div>

    {_img_block(b5['images']['rolling_mean_std'], "Hình 8. Chuỗi AirPassengers kèm Rolling Mean và Rolling Std (window = 12)")}
    {_img_block(b5['images']['seasonal_plot'], "Hình 9. Biểu đồ mùa vụ theo tháng (Seasonal Plot 1949–1960)")}
    {_img_block(b5['images']['heatmap_seasonality'], "Hình 10. Heatmap tính mùa vụ của AirPassengers (Tháng × Năm)")}

    <div class="note-box">
      <strong>Kết luận trực quan hóa (Bài tập 5):</strong>
      <ul>
        <li><strong>Xu hướng &amp; tính dừng (Hình 8):</strong> Rolling Mean và Rolling Std đều đi lên mạnh liên tục ➔ chuỗi <strong>không dừng</strong> cả về trung bình lẫn phương sai.</li>
        <li><strong>Mùa vụ nhân (Hình 9 &amp; 10):</strong> Đỉnh luôn rơi vào hè <strong>T{m5['peak_month_1']}–T{m5['peak_month_2']}</strong>, đáy ở <strong>T{m5['trough_month']}</strong> (kèm nhịp phụ T3, T12); màu Heatmap đậm dần qua từng năm và biên độ phình rộng xác nhận <strong>mùa vụ nhân</strong>.</li>
        <li><strong>Bất thường &amp; biến động YoY:</strong> Không có ngoại lai đột biến trên dữ liệu gốc (<code>{m5['rolling_z_anomaly_count']}</code> điểm); đáng chú ý là năm <strong>{m5['slowest_yoy_year']}</strong> tăng chậm lại (<code>+{m5['slowest_yoy_pct']}%</code> YoY) trước khi bứt tốc trở lại năm 1959–1960.</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 7 -->
  <section id="muc7">
    <h2>7. Kết luận: Dữ liệu có phù hợp để dự báo không?</h2>
    <div class="verdict-box">
      <p><strong>KẾT LUẬN: CÓ — <code>AirPassengers</code> rất phù hợp để xây dựng mô hình dự báo chuỗi thời gian.</strong></p>
      <ul>
        <li><strong>Quy luật mạnh:</strong> Khác hoàn toàn White Noise (<code>ACF(1) = {b1['acf_key']['1']:.4f}</code>, Ljung-Box <code>p &lt; 0.0001</code>), lặp đỉnh đều tại <code>lag 12, 24, 36</code>.</li>
        <li><strong>Cấu trúc rõ:</strong> Xu hướng tăng dài hạn (gấp <strong>{m5['growth_ratio']}×</strong>, CAGR {m5['cagr_pct']}%/năm) kết hợp mùa vụ nhân 12 tháng ổn định.</li>
        <li><strong>Dữ liệu gốc sạch:</strong> Đủ 144 tháng liên tiếp, <code>0</code> missing và <code>0</code> outlier đột biến.</li>
        <li><strong>Hướng mô hình hóa tiếp theo:</strong> Biến đổi <code>log</code>/Box-Cox (ổn định phương sai) + sai phân <code>d = 1, D = 1, s = 12</code> cho <strong>SARIMA / Holt-Winters nhân</strong>, hoặc dùng <code>lag 1, 12, 13</code> cho mô hình học máy.</li>
        <li><strong>Bảng số liệu tra cứu kèm theo:</strong> Toàn bộ giá trị từng lag của Bài 1–3 được xuất tại <code>lab1/docs/report/{escape(md_path.name)}</code> và có thể mở trực tiếp dưới các Hình 2, 3, 5.</li>
      </ul>
    </div>
  </section>

  <footer>
    Báo cáo tự động tổng hợp bởi <code>lab1/scripts/bai6_report.py</code> từ 5 module <code>bai1..bai5</code> — Nhúng trực tiếp 10 ảnh PNG dạng Base64.
  </footer>
</div>
</body>
</html>
"""

    output_path.write_text(html_content, encoding="utf-8")
    if logger is not None:
        logger.info(
            "Bài 6 hoàn thành: HTML=%s (%.1f KB) | MD=%s (%.1f KB)",
            output_path,
            output_path.stat().st_size / 1024,
            md_path,
            md_path.stat().st_size / 1024,
        )
    return output_path


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))

    import bai1_acf_pacf
    import bai2_white_noise
    import bai3_decomposition
    import bai4_data_quality
    import bai5_visualization

    results = {
        "bai1": bai1_acf_pacf.run(),
        "bai2": bai2_white_noise.run(),
        "bai3": bai3_decomposition.run(),
        "bai4": bai4_data_quality.run(),
        "bai5": bai5_visualization.run(),
    }
    report_path = run(results)
    md_path = report_path.parent / "acf_pacf_values.md"
    print(f"Đã dựng HTML (7 mục, 10 ảnh Base64): {report_path} ({report_path.stat().st_size / 1024:.1f} KB)")
    print(f"Đã xuất MD bảng ACF/PACF           : {md_path} ({md_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
