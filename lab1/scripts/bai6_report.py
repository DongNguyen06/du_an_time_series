"""Bài tập 6 (Chương 2): Tổng hợp kết quả Bài 1–5 thành báo cáo HTML tự chứa 7 mục."""

import base64
from datetime import datetime
from html import escape
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB1_DIR = SCRIPTS_DIR.parent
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


def run(
    results: dict,
    output_html: Path = DEFAULT_REPORT_PATH,
    logger=None,
) -> Path:
    """Dựng báo cáo HTML tự chứa 7 mục từ dict kết quả của Bài 1 → Bài 5."""
    output_path = Path(output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)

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
    c5 = b5["conclusion"]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    raw_missing_total = sum(ds["missing_raw"].values())

    # Bảng ACF / PACF (Bài 1)
    acf_pacf_rows = "".join(
        f"<tr><td>Lag {k}</td><td>{b1['acf_key'][k]:.4f}</td><td>{b1['pacf_key'][k]:.4f}</td></tr>"
        for k in b1["acf_key"]
    )
    top_pacf_str = ", ".join(f"Lag {lag} ({val:+.4f})" for lag, val in b1["top_pacf_lags"])

    # 5 dòng so sánh White Noise vs AirPassengers (Bài 2)
    b2_lags = b2["lags"]
    wn_lb = wn["ljung_box"][b2_lags]
    ap_lb = ap2["ljung_box"][b2_lags]
    wn_in_pct = round(wn["in_band_count"] / b2_lags * 100, 1)
    five_lines_html = "".join(f"<li>{escape(line)}</li>" for line in b2["conclusion"]["five_lines"])

    # Phần dư & Ljung-Box (Bài 3)
    b3_lags = 36
    b3_sig_preview = ", ".join(f"lag {lag} ({val:+.4f})" for lag, val in b3["sig_lags"][:8])
    if b3["n_sig_lags"] == 0 and b3["lb_p12"] > 0.05 and b3["lb_p24"] > 0.05:
        resid_verdict = (
            f"Phần dư có 0/{b3_lags} lag vượt ngưỡng ±{b3['ci_95']:.4f} và Ljung-Box p &gt; 0.05 "
            "➔ <strong>giống White Noise</strong>."
        )
    else:
        resid_verdict = (
            f"Phần dư dao động quanh 1.0 (mean = <strong>{b3['resid_mean']:.4f}</strong>, "
            f"std = <strong>{b3['resid_std']:.4f}</strong>), nhưng có <strong>{b3['n_sig_lags']}/{b3_lags} lag</strong> "
            f"vượt ngưỡng tin cậy 95% cố định (±{b3['ci_95']:.4f}), nổi bật ở {escape(b3_sig_preview)}; "
            f"kiểm định <strong>Ljung-Box</strong> cho p(lag 12) = <code>{_fmt_p(b3['lb_p12'])}</code> và "
            f"p(lag 24) = <code>{_fmt_p(b3['lb_p24'])}</code> (&lt; 0.05). "
            "➔ Phần dư <strong>chưa hoàn toàn giống White Noise</strong> vì Classical giả định hệ số mùa vụ cố định qua mọi năm."
        )

    # Bảng so sánh Missing (Bài 4)
    missing_rows_html = "".join(
        f"<tr><td>{r['date']}</td><td>{r['actual']:.2f}</td><td>{r['ffill']:.2f}</td><td>{r['interp']:.2f}</td></tr>"
        for r in m4["comparison_rows"]
    )
    better_impute = "Interpolation (nội suy thời gian)" if m4["interp_mae"] < m4["ffill_mae"] else "Forward-fill"

    # Bảng Spike giả lập (Bài 4)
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
    font-family: "Segoe UI", Arial, sans-serif;
    line-height: 1.6;
    color: var(--text);
    background: var(--bg);
    margin: 0;
    padding: 24px 16px;
  }}
  .container {{
    max-width: 1040px;
    margin: 0 auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 32px 36px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.05);
  }}
  header {{
    border-bottom: 3px solid var(--primary);
    padding-bottom: 14px;
    margin-bottom: 24px;
  }}
  header h1 {{
    margin: 0 0 6px 0;
    color: var(--primary);
    font-size: 1.65rem;
  }}
  header p {{
    margin: 0;
    color: var(--muted);
    font-size: 0.95rem;
  }}
  nav.toc {{
    background: #f0f5fa;
    border-left: 4px solid var(--accent);
    padding: 12px 18px;
    border-radius: 6px;
    margin-bottom: 28px;
    font-size: 0.94rem;
  }}
  nav.toc a {{
    color: var(--primary);
    text-decoration: none;
    margin-right: 14px;
    white-space: nowrap;
  }}
  nav.toc a:hover {{ text-decoration: underline; }}
  section {{
    margin-bottom: 34px;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--border);
  }}
  section:last-of-type {{ border-bottom: none; }}
  h2 {{
    color: var(--primary);
    font-size: 1.3rem;
    margin: 0 0 12px 0;
  }}
  h3 {{
    color: var(--accent);
    font-size: 1.05rem;
    margin: 18px 0 8px 0;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin: 14px 0 18px 0;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
  }}
  .kpi .label {{
    font-size: 0.8rem;
    color: var(--muted);
    text-transform: uppercase;
  }}
  .kpi .val {{
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--primary);
    margin-top: 2px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0 16px 0;
    font-size: 0.92rem;
  }}
  th, td {{
    border: 1px solid var(--border);
    padding: 8px 10px;
    text-align: left;
  }}
  th {{
    background: #eef4f9;
    color: var(--primary);
    font-weight: 600;
  }}
  pre {{
    background: #f4f6f8;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px 14px;
    overflow-x: auto;
    font-size: 0.85rem;
    line-height: 1.45;
  }}
  figure.chart {{
    margin: 16px 0;
    text-align: center;
  }}
  figure.chart img {{
    max-width: 100%;
    height: auto;
    border: 1px solid var(--border);
    border-radius: 6px;
  }}
  figure.chart figcaption {{
    margin-top: 6px;
    font-size: 0.88rem;
    color: var(--muted);
    font-style: italic;
  }}
  .note-box {{
    background: #f8fbff;
    border-left: 4px solid var(--accent);
    padding: 12px 16px;
    border-radius: 6px;
    margin: 12px 0;
  }}
  .verdict-box {{
    background: var(--ok-bg);
    border-left: 5px solid var(--ok-border);
    padding: 16px 20px;
    border-radius: 8px;
    margin: 14px 0;
  }}
  ul, ol {{ padding-left: 22px; }}
  li {{ margin-bottom: 6px; }}
  footer {{
    margin-top: 24px;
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
    <p>Bộ dữ liệu <code>{escape(ds['file_name'])}</code> ghi nhận tổng số hành khách hàng không quốc tế theo từng tháng (đơn vị: nghìn người), là chuỗi thời gian đơn biến liên tục, không thiếu dữ liệu.</p>

    <div class="kpi-grid">
      <div class="kpi"><div class="label">Số quan sát</div><div class="val">{ds['count']} tháng</div></div>
      <div class="kpi"><div class="label">Thời gian</div><div class="val">{ds['start_date']} → {ds['end_date']}</div></div>
      <div class="kpi"><div class="label">Tần suất</div><div class="val">{escape(ds['freq'])} (Tháng)</div></div>
      <div class="kpi"><div class="label">Trung bình ± ĐLC</div><div class="val">{ds['mean']} ± {ds['std']}</div></div>
      <div class="kpi"><div class="label">Min / Max</div><div class="val">{ds['min']} / {ds['max']}</div></div>
      <div class="kpi"><div class="label">Thiếu dữ liệu gốc</div><div class="val">{raw_missing_total} (0%)</div></div>
    </div>

    <table>
      <thead>
        <tr><th>Chỉ số thống kê</th><th>Giá trị</th><th>Ghi chú</th></tr>
      </thead>
      <tbody>
        <tr><td>Kích thước bảng (shape)</td><td>{ds['shape'][0]} dòng × {ds['shape'][1]} cột</td><td>Cột: <code>{escape(', '.join(ds['columns']))}</code></td></tr>
        <tr><td>Nhỏ nhất (Min)</td><td>{ds['min']}</td><td>Tháng {ds['min_date']}</td></tr>
        <tr><td>Tứ phân vị Q1 / Trung vị / Q3</td><td>{ds['q1']} / {ds['median']} / {ds['q3']}</td><td>Phân phối mở rộng theo đà tăng dài hạn</td></tr>
        <tr><td>Lớn nhất (Max)</td><td>{ds['max']}</td><td>Tháng {ds['max_date']}</td></tr>
      </tbody>
    </table>

    <h3>Xem trước dữ liệu gốc (<code>head(5)</code> và <code>info()</code>)</h3>
    <pre>{escape(ds['head_text'])}

--- df.info() ---
{escape(ds['info_text'])}</pre>

    {_img_block(b1['images']['raw_series'], "Hình 1. Chuỗi thời gian gốc AirPassengers (1949–1960)")}
  </section>

  <!-- MỤC 2 -->
  <section id="muc2">
    <h2>2. Kiểm tra ACF và PACF (Bài tập 1)</h2>
    <p>Tính và vẽ hàm tự tương quan (ACF — dải tin cậy Bartlett 95%) cùng tự tương quan riêng phần (PACF — ngưỡng cố định ±{b1['pacf_ci_bound']}) đến <strong>{b1['lags']} lags</strong>.</p>

    {_img_block(b1['images']['acf_pacf'], f"Hình 2. Biểu đồ ACF và PACF của AirPassengers đến {b1['lags']} lags")}

    <table>
      <thead>
        <tr><th>Độ trễ</th><th>ACF</th><th>PACF</th></tr>
      </thead>
      <tbody>
        {acf_pacf_rows}
      </tbody>
    </table>

    <div class="note-box">
      <strong>Kết luận Bài tập 1:</strong>
      <ul>
        <li><strong>Tự tương quan:</strong> {escape(b1['conclusion']['tu_tuong_quan'])}</li>
        <li><strong>Xu hướng và mùa vụ:</strong> {escape(b1['conclusion']['xu_huong_mua_vu'])}</li>
        <li><strong>Lag quan trọng nhất:</strong> {escape(b1['conclusion']['lag_quan_trong'])} <em>(Top 5 PACF: {escape(top_pacf_str)})</em>.</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 3 -->
  <section id="muc3">
    <h2>3. Kiểm tra White Noise và so sánh với AirPassengers (Bài tập 2)</h2>
    <p>Sinh <strong>{b2['n_points']} điểm</strong> White Noise <code>N(0, 1)</code> (<code>seed = {b2['seed']}</code>) bằng NumPy, kiểm tra ngưỡng tin cậy 95% cố định <code>±1.96/√N</code> và kiểm định <strong>Ljung-Box</strong> đặt cạnh chuỗi <code>AirPassengers</code> cùng <code>lags = {b2_lags}</code>.</p>

    {_img_block(b2['images']['white_noise_vs_ap'], "Hình 3. So sánh chuỗi và ACF giữa White Noise (1.000 điểm) và AirPassengers")}

    <table>
      <thead>
        <tr><th>Tiêu chí so sánh</th><th>White Noise ({b2['n_points']} điểm)</th><th>AirPassengers ({ap2['n']} tháng)</th></tr>
      </thead>
      <tbody>
        <tr><td>Trung bình / Độ lệch chuẩn</td><td>{wn['mean']} / {wn['std']}</td><td>{ds['mean']} / {ds['std']}</td></tr>
        <tr><td>Ngưỡng tin cậy 95% cố định (±1.96/√N)</td><td>±{wn['ci_bound']}</td><td>±{ap2['ci_bound']}</td></tr>
        <tr><td>Số lag vượt ngưỡng 95% (1–{b2_lags})</td><td>{wn['sig_count']}/{b2_lags} ({wn_in_pct}% nằm trong dải)</td><td>{ap2['sig_count']}/{b2_lags} vượt ngưỡng</td></tr>
        <tr><td>ACF(1) / ACF(12)</td><td>{wn['acf_key']['1']:.4f} / {wn['acf_key']['12']:.4f}</td><td>{ap2['acf_key']['1']:.4f} / {ap2['acf_key']['12']:.4f}</td></tr>
        <tr><td>Ljung-Box (lag {b2_lags})</td><td>Q = {wn_lb['stat']}, p = {_fmt_p(wn_lb['p_value'])}</td><td>Q = {ap_lb['stat']}, p = {_fmt_p(ap_lb['p_value'])}</td></tr>
      </tbody>
    </table>

    <p><em>Ghi chú ngưỡng 95%:</em> Ở Bài 1, biểu đồ ACF dùng dải hình phễu Bartlett (cộng dồn phương sai các lag trước nên báo {b1['acf_sig_count']}/{b1['lags']} lag vượt ngưỡng); ở Bài 2, để kiểm định chuẩn giả thuyết White Noise, ta dùng dải cố định <code>±1.96/√N</code> nên cả {ap2['sig_count']}/{b2_lags} lag của <code>AirPassengers</code> đều vượt ngưỡng.</p>

    <div class="note-box">
      <strong>Kiểm tra ngưỡng 95%:</strong> {escape(b2['conclusion']['kiem_tra_white_noise'])}
      <br><br>
      <strong>5 dòng mô tả sự khác nhau giữa ACF của White Noise và AirPassengers:</strong>
      <ol>
        {five_lines_html}
      </ol>
    </div>
  </section>

  <!-- MỤC 4 -->
  <section id="muc4">
    <h2>4. Phân rã chuỗi thời gian — Decomposition (Bài tập 3)</h2>
    <p>Áp dụng <strong>Classical Multiplicative Decomposition</strong> (<em>Y<sub>t</sub> = T<sub>t</sub> × S<sub>t</sub> × R<sub>t</sub></em>, <code>period = 12</code>) vì biên độ dao động mùa vụ tăng mạnh theo thời gian (từ {m5['amp_1949']} năm 1949 lên {m5['amp_1960']} năm 1960).</p>

    {_img_block(b3['images'][0], "Hình 4. Phân rã 4 thành phần: Observed, Trend, Seasonal, Residual (Classical Multiplicative)")}
    {_img_block(b3['images'][1], "Hình 5. Biểu đồ ACF của phần dư Residual (36 lags, ngưỡng cố định CI 95%)")}

    <div class="note-box">
      <strong>Mô tả kết quả phân rã (Bài tập 3):</strong>
      <ul>
        <li><strong>Xu hướng (Trend):</strong> Tăng rõ rệt và liên tục từ <strong>{b3['trend_start']}</strong> (1949-07) lên <strong>{b3['trend_end']}</strong> (1960-06), tổng mức tăng <strong>+{b3['trend_pct']}%</strong> <em>(mất 12 giá trị NaN ở 2 biên do trung bình trượt 12 tháng)</em>.</li>
        <li><strong>Mùa vụ (Seasonal):</strong> Rất mạnh và lặp lại đều theo chu kỳ 12 tháng — đỉnh cao nhất rơi vào <strong>Tháng {b3['peak_month']}</strong> (chỉ số <strong>{b3['peak_val']:.4f}</strong>, cao hơn nền +{(b3['peak_val'] - 1) * 100:.2f}%), đáy thấp nhất ở <strong>Tháng {b3['trough_month']}</strong> (chỉ số <strong>{b3['trough_val']:.4f}</strong>, thấp hơn nền {(b3['trough_val'] - 1) * 100:.2f}%), biên độ mùa vụ đạt <strong>{b3['seasonal_range_pct']}%</strong>.</li>
        <li><strong>Phần dư (Residual) có giống White Noise không?</strong> {resid_verdict}</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 5 -->
  <section id="muc5">
    <h2>5. Vấn đề chất lượng dữ liệu (Bài tập 4)</h2>

    <h3>5.1. Kiểm tra và xử lý dữ liệu thiếu (Missing Values)</h3>
    <p>Dữ liệu gốc <code>AirPassengers.csv</code> sạch (<code>isna().sum() = {m4['raw_missing_count']}</code>). Trên bản sao thực nghiệm, ta giả lập <strong>{m4['simulated_missing_count']} giá trị <code>NaN</code></strong> (4 điểm lẻ và 1 đoạn 3 tháng liên tiếp <code>1953-08 → 1953-10</code>) để đối chiếu <strong>Forward-fill</strong> và <strong>Time Interpolation</strong>:</p>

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

    <p class="note-box"><strong>Nhận xét Missing:</strong> <strong>{better_impute}</strong> vượt trội rõ rệt (<code>MAE = {m4['interp_mae']}</code>, <code>RMSE = {m4['interp_rmse']}</code> so với <code>MAE = {m4['ffill_mae']}</code>, <code>RMSE = {m4['ffill_rmse']}</code> của Forward-fill), đặc biệt ở đoạn thiếu 3 tháng liên tiếp nơi Forward-fill bị bẹt ngang theo bậc thang.</p>

    <h3>5.2. Phát hiện và xử lý điểm ngoại lai (Outliers)</h3>
    <p><strong>Kiểm tra trên dữ liệu gốc (144 tháng):</strong></p>
    <table>
      <thead>
        <tr><th>Phương pháp</th><th>Ngưỡng áp dụng</th><th>Số điểm phát hiện (gốc)</th><th>Chi tiết</th></tr>
      </thead>
      <tbody>
        <tr><td>Z-score (toàn chuỗi)</td><td>|z| &gt; 3.0</td><td>{o_raw['z_count']} điểm</td><td>|z| lớn nhất = {o_raw['z_max_abs']} ({escape(_fmt_dates(o_raw['z_dates']))})</td></tr>
        <tr><td>IQR (toàn chuỗi)</td><td>[{o_raw['iqr_bounds'][0]}, {o_raw['iqr_bounds'][1]}]</td><td>{o_raw['iqr_count']} điểm</td><td>{escape(_fmt_dates(o_raw['iqr_dates']))}</td></tr>
        <tr><td>Rolling mean/std (12 tháng láng giềng)</td><td>window = {b4['window']}, ±3·std</td><td>{o_raw['roll_count']} điểm</td><td>{escape(_fmt_dates(o_raw['roll_dates']))}</td></tr>
      </tbody>
    </table>

    <p><strong>Thử nghiệm phát hiện &amp; xử lý trên bản sao chèn 2 điểm spike giả lập (×{o_sim['factor']}):</strong></p>
    <table>
      <thead>
        <tr><th>Tháng giả lập</th><th>Giá trị gốc</th><th>Giá trị spike</th><th>Sau xử lý (nội suy)</th></tr>
      </thead>
      <tbody>
        {spike_rows_html}
      </tbody>
    </table>
    <ul>
      <li><strong>So sánh 3 phương pháp trên chuỗi có spike:</strong> Z-score toàn chuỗi bắt <code>{escape(_fmt_dates(o_sim['z_dates']))}</code>; IQR toàn chuỗi bắt <code>{escape(_fmt_dates(o_sim['iqr_dates']))}</code>; <strong>Rolling mean/std (12 tháng láng giềng)</strong> bắt chính xác <code>{escape(_fmt_dates(o_sim['roll_dates']))}</code> — minh họa rõ lý do Z-score/IQR toàn chuỗi dễ bỏ sót spike cục bộ khi chuỗi có xu hướng tăng dài hạn.</li>
      <li><strong>Khôi phục sau xử lý:</strong> Thay các điểm outlier phát hiện bằng nội suy thời gian giúp xóa gai nhọn và đưa sai số trung bình tại 2 vị trí về <code>MAE = {o_sim['cleaned_mae']}</code>.</li>
    </ul>

    {_img_block(b4['images']['outliers_before_after'], "Hình 7. Trước và sau xử lý Outliers bằng Rolling mean/std và nội suy thời gian")}
  </section>

  <!-- MỤC 6 -->
  <section id="muc6">
    <h2>6. Ý nghĩa trực quan hóa dữ liệu (Bài tập 5)</h2>

    <div class="kpi-grid">
      <div class="kpi"><div class="label">TB năm 1949 → 1960</div><div class="val">{m5['mean_1949']} → {m5['mean_1960']}</div></div>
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
        <li><strong>Xu hướng chung:</strong> {escape(c5['xu_huong'])}</li>
        <li><strong>Mùa vụ nổi bật:</strong> {escape(c5['mua_vu'])}</li>
        <li><strong>Bất thường &amp; biến động YoY:</strong> {escape(c5['bat_thuong'])}</li>
      </ul>
    </div>
  </section>

  <!-- MỤC 7 -->
  <section id="muc7">
    <h2>7. Kết luận: Dữ liệu có phù hợp để dự báo không?</h2>
    <div class="verdict-box">
      <p><strong>KẾT LUẬN: CÓ — Bộ dữ liệu <code>AirPassengers</code> rất phù hợp để xây dựng mô hình dự báo chuỗi thời gian.</strong></p>
      <ul>
        <li><strong>Cấu trúc quy luật mạnh (khác hoàn toàn White Noise):</strong> <code>ACF(1) = {b1['acf_key']['1']:.4f}</code>, kiểm định Ljung-Box ở lag {b2_lags} cho <code>p = {_fmt_p(ap_lb['p_value'])}</code> (bác bỏ hoàn toàn giả thuyết nhiễu trắng) và các đỉnh chu kỳ lặp đều tại lag 12, 24, 36.</li>
        <li><strong>Xu hướng &amp; mùa vụ rõ rệt:</strong> Tăng trưởng dài hạn gấp <strong>{m5['growth_ratio']} lần</strong> (CAGR ≈ {m5['cagr_pct']}%/năm) kết hợp mùa vụ nhân 12 tháng ổn định (đỉnh Tháng {b3['peak_month']}–{m5['peak_month_2']}, đáy Tháng {b3['trough_month']}).</li>
        <li><strong>Chất lượng dữ liệu gốc sạch:</strong> Đủ 144 tháng liên tiếp (<code>0</code> giá trị thiếu, <code>0</code> ngoại lai đột biến trên dữ liệu gốc).</li>
        <li><strong>Khuyến nghị tiền xử lý trước khi huấn luyện mô hình (Chương 3–5):</strong> Vì chuỗi không dừng cả trung bình lẫn phương sai (Rolling Mean và Rolling Std đều tăng mạnh), cần biến đổi <code>log</code> hoặc Box-Cox (ổn định phương sai) kết hợp sai phân bậc 1 (<code>d = 1</code>) và sai phân mùa vụ (<code>D = 1, s = 12</code>) cho <strong>SARIMA / Holt-Winters nhân</strong>, hoặc đưa các độ trễ trực tiếp quan trọng từ PACF (<code>lag 1, 12, 13</code>) vào mô hình học máy.</li>
      </ul>
    </div>
  </section>

  <footer>
    Báo cáo tự động tổng hợp bởi <code>lab1/scripts/bai6_report.py</code> từ kết quả của 5 module <code>bai1..bai5</code> — Toàn bộ 10 ảnh được nhúng trực tiếp dạng Base64.
  </footer>
</div>
</body>
</html>
"""

    output_path.write_text(html_content, encoding="utf-8")
    if logger is not None:
        logger.info(
            "Bài 6 hoàn thành: đã xuất báo cáo HTML tại %s (%.1f KB)",
            output_path,
            output_path.stat().st_size / 1024,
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
    print(f"Đã dựng báo cáo HTML (7 mục, nhúng 10 ảnh Base64): {report_path} ({report_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
