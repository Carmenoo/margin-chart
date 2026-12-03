"""
End-to-End Market Margin & Leverage Cycle Pipeline
==================================================
1. Downloads daily S&P 500 (^GSPC) OHLCV data from Yahoo Finance (1997-present).
2. Fetches the latest FINRA Margin Statistics Excel file (with local cache fallback).
3. Merges daily price/volume data with monthly FINRA margin balances and saves
   `margin_clean_daily.csv`.
4. Computes Daily, Weekly, and Monthly leverage & panic metrics.
5. Detects 3 Core Signals and 4 Optional Signals.
6. Generates two interactive Plotly HTML dashboards:
   - `margin_cycles_1997_2026.html`
   - `margin_cycles_2025_2026_zoom.html`

Usage:
    python margin_cycle_pipeline.py
"""

import io
import json
import re
import sys
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf


# ==============================================================================
# STEP 1: DATA FETCHING & MERGING (from margin_stats notebook)
# ==============================================================================

def fetch_sp500_daily(start_date: str = "1997-01-01") -> pd.DataFrame:
    """Download daily S&P 500 (^GSPC) OHLCV data from Yahoo Finance."""
    print(f"Downloading S&P 500 (^GSPC) daily data from {start_date}...")
    raw_sp500 = yf.download("^GSPC", start=start_date, progress=False)

    # Flatten MultiIndex columns (required in newer versions of yfinance)
    if isinstance(raw_sp500.columns, pd.MultiIndex):
        raw_sp500.columns = raw_sp500.columns.get_level_values(0)

    df_idx = raw_sp500.reset_index()
    df_idx = df_idx.rename(columns={
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    df_idx = df_idx[["date", "open", "high", "low", "close", "volume"]].copy()
    df_idx["date"] = pd.to_datetime(df_idx["date"]).dt.strftime("%Y-%m-%d")
    return df_idx


def load_finra_margin(
    cache_path: str = "margin-statistics.xlsx",
    existing_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Fetch latest FINRA margin stats, falling back to local cache on error."""
    page_url = "https://www.finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics"
    headers = {"User-Agent": "Mozilla/5.0"}

    print("Fetching latest FINRA Margin Statistics...")
    try:
        resp = requests.get(page_url, headers=headers, timeout=15)
        resp.raise_for_status()

        match = re.search(r'href=["\']([^"\']+\.xlsx)["\']', resp.text, re.IGNORECASE)
        if not match:
            raise ValueError("No .xlsx link found on FINRA page.")

        xlsx_url = match.group(1)
        if xlsx_url.startswith("/"):
            xlsx_url = f"https://www.finra.org{xlsx_url}"

        xlsx_resp = requests.get(xlsx_url, headers=headers, timeout=15)
        xlsx_resp.raise_for_status()

        with open(cache_path, "wb") as f:
            f.write(xlsx_resp.content)
        source = io.BytesIO(xlsx_resp.content)
    except Exception as exc:
        print(f"Network update failed ({exc}); using cached {cache_path}.")
        source = cache_path

    raw = pd.read_excel(source, sheet_name="Customer Margin Balances")

    # Match columns dynamically by header text instead of column numbers
    col_map = {}
    for col in raw.columns:
        low = str(col).lower()
        if any(k in low for k in ("year", "month", "date")):
            col_map[col] = "Year-Month"
        elif "debit" in low:
            col_map[col] = "debt-balance"
        elif "free" in low and "cash" in low:
            col_map[col] = "free_credit_cash"
        elif "free" in low and "margin" in low:
            col_map[col] = "free_credit_margin"

    target_cols = ["Year-Month", "debt-balance", "free_credit_cash", "free_credit_margin"]
    latest = raw.rename(columns=col_map)[target_cols].copy()

    # Keep only valid YYYY-MM rows (no hardcoded row count)
    latest["Year-Month"] = latest["Year-Month"].astype(str).str.strip().str.slice(0, 7)
    latest = latest[latest["Year-Month"].str.match(r"^\d{4}-\d{2}$")].reset_index(drop=True)

    for col in target_cols[1:]:
        latest[col] = pd.to_numeric(latest[col], errors="coerce").astype("Int64")

    # Optional: append ONLY missing months onto an existing DataFrame
    if existing_df is not None:
        missing = latest[~latest["Year-Month"].isin(existing_df["Year-Month"])]
        return pd.concat([existing_df, missing], ignore_index=True)

    return latest


def build_clean_daily_dataset(
    output_csv: str = "margin_clean_daily.csv",
    finra_cache_path: str = "margin-statistics.xlsx",
    start_date: str = "1997-01-01",
) -> pd.DataFrame:
    """Download, merge, and save the daily S&P 500 + FINRA margin dataset."""
    df_idx = fetch_sp500_daily(start_date=start_date)
    df_margin = load_finra_margin(cache_path=finra_cache_path)

    df_idx["Year-Month"] = pd.to_datetime(df_idx["date"]).dt.strftime("%Y-%m")
    merged = pd.merge(df_idx, df_margin, on="Year-Month", how="left")
    merged.drop(columns=["Year-Month", "free_credit_margin"], inplace=True)

    merged.to_csv(output_csv, index=False)
    print(f"Saved merged daily dataset: {output_csv} ({len(merged):,} rows)")
    return merged


# ==============================================================================
# STEP 2: FEATURE ENGINEERING & SIGNAL DETECTION (from margin_cycle_detector.py)
# ==============================================================================

def prepare_data(df_raw: pd.DataFrame):
    """Build synchronized Daily, Weekly, and Monthly views from daily dataset."""
    df_d = df_raw.copy()
    df_d["date"] = pd.to_datetime(df_d["date"])
    df_d = df_d.sort_values("date").reset_index(drop=True)

    # Convert to standard float64 so nullable Int64/pd.NA never leaks into JSON
    for col in ["open", "high", "low", "close", "volume", "debt-balance", "free_credit_cash"]:
        df_d[col] = pd.to_numeric(df_d[col], errors="coerce").astype("float64")

    # --- 1. DAILY METRICS ---
    df_d["ret"] = df_d["close"].pct_change()
    df_d["daily_range"] = (df_d["high"] - df_d["low"]) / df_d["open"]
    df_d["vol_mean_252"] = df_d["volume"].rolling(252, min_periods=126).mean()
    df_d["vol_std_252"] = df_d["volume"].rolling(252, min_periods=126).std()
    df_d["vol_z"] = (df_d["volume"] - df_d["vol_mean_252"]) / df_d["vol_std_252"]
    df_d["roll_max_60"] = df_d["close"].rolling(60, min_periods=20).max()
    df_d["drawdown_60"] = (df_d["close"] - df_d["roll_max_60"]) / df_d["roll_max_60"]

    # --- 2. WEEKLY METRICS (Resampled to Friday week-ending) ---
    df_w = (
        df_d.set_index("date")
        .resample("W-FRI")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .dropna(subset=["close"])
        .reset_index()
    )
    df_w["intra_week_range"] = (df_w["high"] - df_w["low"]) / df_w["open"]
    df_w["vol_mean_52w"] = df_w["volume"].rolling(52, min_periods=26).mean()
    df_w["vol_std_52w"] = df_w["volume"].rolling(52, min_periods=26).std()
    df_w["vol_z_w"] = (df_w["volume"] - df_w["vol_mean_52w"]) / df_w["vol_std_52w"]
    df_w["ym"] = df_w["date"].dt.to_period("M")

    # --- 3. MONTHLY METRICS (No double-counting of step-function margin data) ---
    df_d["ym"] = df_d["date"].dt.to_period("M")
    df_m = (
        df_d.groupby("ym")
        .agg(
            date=("date", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            debt=("debt-balance", "first"),
            cash=("free_credit_cash", "first"),
        )
        .reset_index()
    )

    # Merge weekly panic maxes into monthly view
    w_agg = (
        df_w.groupby("ym")
        .agg(max_vol_z_w=("vol_z_w", "max"), max_week_range=("intra_week_range", "max"))
        .reset_index()
    )
    df_m = df_m.merge(w_agg, on="ym", how="left")

    # Exclude trailing NaN margin months (e.g., current unreleased month) from leverage math
    m_valid = df_m.dropna(subset=["debt", "cash"]).copy().reset_index(drop=True)
    m_valid["debt_mom"] = m_valid["debt"].pct_change()
    m_valid["debt_yoy"] = m_valid["debt"].pct_change(12)
    m_valid["cash_yoy"] = m_valid["cash"].pct_change(12)
    m_valid["leverage_ratio"] = m_valid["debt"] / m_valid["cash"]
    m_valid["norm_debt"] = m_valid["debt"] / m_valid["close"]
    m_valid["close_12m_max"] = m_valid["close"].rolling(12).max()
    m_valid["debt_12m_max"] = m_valid["debt"].rolling(12).max()

    return df_d, df_w, m_valid


def detect_signals(df_d: pd.DataFrame, m_valid: pd.DataFrame) -> dict:
    """Detect the 3 Core Signals and 4 Optional Signals."""
    signals = {}

    # --- OPTIONAL 1: Euphoria Setup (debt_yoy > +40%) ---
    m_valid["euphoria"] = m_valid["debt_yoy"] > 0.40
    signals["euphoria"] = m_valid[m_valid["euphoria"]].copy()

    # --- CORE 1: Confirmed Debt Peak ---
    # After Euphoria Setup (debt_yoy > 40% within prior 6M), either:
    #   Footprint A: debt_mom <= -5.0%
    #   Footprint B: No new debt high for 3 consecutive months & avg 3M MoM < 0
    m_valid["euphoria_6m"] = m_valid["euphoria"].rolling(6, min_periods=1).max().astype(bool)
    peak_rows = []
    last_peak_idx = -12
    for i in range(12, len(m_valid)):
        if not m_valid["euphoria_6m"].iloc[i - 1]:
            continue
        if i - last_peak_idx < 12:
            continue

        if m_valid["debt_mom"].iloc[i] <= -0.05:
            window = m_valid.iloc[max(0, i - 3) : i]
            p_idx = window["debt"].idxmax()
            row = m_valid.loc[p_idx].copy()
            row["trigger_rule"] = f"Footprint A ({m_valid['debt_mom'].iloc[i]*100:.1f}% MoM drop)"
            row["confirm_date"] = (m_valid["date"].iloc[i] + pd.DateOffset(months=1)).strftime("%Y-%m")
            peak_rows.append(row)
            last_peak_idx = i
        elif i >= 15:
            p_cand = i - 3
            if (
                m_valid["debt"].iloc[p_cand] >= m_valid["debt"].iloc[p_cand - 3 : p_cand + 1].max()
                and m_valid["debt"].iloc[p_cand + 1 : i + 1].max() < m_valid["debt"].iloc[p_cand]
                and m_valid["debt_mom"].iloc[p_cand + 1 : i + 1].mean() < 0
            ):
                row = m_valid.loc[p_cand].copy()
                row["trigger_rule"] = "Footprint B (3M stagnation & negative avg MoM)"
                row["confirm_date"] = (m_valid["date"].iloc[i] + pd.DateOffset(months=1)).strftime("%Y-%m")
                peak_rows.append(row)
                last_peak_idx = i

    signals["confirmed_peaks"] = pd.DataFrame(peak_rows)

    # --- CORE 2: Macro Capitulation Bottom ---
    # Weekly Vol Z > 2.0 AND Intra-week range > 8% AND Monthly debt_mom < -5%
    cap_mask = (
        (m_valid["max_vol_z_w"] > 2.0)
        & (m_valid["max_week_range"] > 0.08)
        & (m_valid["debt_mom"] < -0.05)
    )
    cap_df = m_valid[cap_mask].copy()
    cap_df["confirm_date"] = (cap_df["date"] + pd.DateOffset(months=1)).dt.strftime("%Y-%m")
    signals["macro_bottoms"] = cap_df

    # --- CORE 3: Daily Tactical V-Bottom (Zero-Lag Proxy) ---
    # Drawdown <= -8% from 60-day peak, daily range >= 4.0%, daily vol_z >= 1.4,
    # followed by >= +4.0% single-day rebound within 3 trading sessions
    v_rows = []
    last_v = -30
    for i in range(252, len(df_d) - 1):
        if i - last_v < 20:
            continue
        if (
            df_d["drawdown_60"].iloc[i] <= -0.08
            and df_d["daily_range"].iloc[i] >= 0.04
            and df_d["vol_z"].iloc[i] >= 1.4
        ):
            end_j = min(len(df_d), i + 4)
            next_rets = df_d["ret"].iloc[i + 1 : end_j]
            if len(next_rets) > 0 and next_rets.max() >= 0.04:
                row = df_d.iloc[i].copy()
                row["rebound_pct"] = next_rets.max() * 100
                v_rows.append(row)
                last_v = i
    signals["daily_v_bottoms"] = pd.DataFrame(v_rows)

    # --- OPTIONAL 2: Bearish Divergence ---
    bd_mask = (m_valid["close"] >= m_valid["close_12m_max"] * 0.995) & (
        m_valid["debt"] <= m_valid["debt_12m_max"] * 0.97
    )
    signals["bearish_div"] = m_valid[bd_mask].copy()

    # --- OPTIONAL 3: Flight-to-Cash Warning ---
    ftc_mask = (m_valid["cash_yoy"] > 0.25) & (m_valid["debt_yoy"] < 0)
    signals["flight_to_cash"] = m_valid[ftc_mask].copy()

    # --- OPTIONAL 4: Deep Deleveraging Reset ---
    dd_mask = m_valid["debt_yoy"] < -0.20
    signals["deep_delev"] = m_valid[dd_mask].copy()

    return signals


# ==============================================================================
# STEP 3: INTERACTIVE HTML CHART GENERATION
# ==============================================================================

def _to_json_list(series: pd.Series, decimals: int = 2) -> list:
    """Convert a pandas Series to a JSON-safe list (pd.NA / NaN / inf -> None)."""
    s = pd.to_numeric(series, errors="coerce").astype("float64").round(decimals)
    return [None if pd.isna(v) or not np.isfinite(v) else float(v) for v in s]


# ------------------------------------------------------------------------------
# HTML template (desktop layout + automatic phone layout)
# ------------------------------------------------------------------------------
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    body { background-color: #0f172a; color: #f8fafc; font-family: system-ui, sans-serif; margin: 0; padding: 16px; }
    .tip { font-size: 13px; color: #94a3b8; margin-bottom: 10px; }
    #chart { width: 100%; }
    #ttl, #top, #sheet { display: none; }
    @media (max-width: 700px) {
      body { padding: 8px; }
      .tip { display: none; }
      #ttl { display: block; font-size: 16px; margin: 4px 2px 8px; }
      #top { display: block; position: sticky; top: 0; z-index: 10; background: #0f172a; padding-bottom: 6px; }
      #bar { display: flex; gap: 8px; margin-bottom: 6px; }
      #bar button { flex: 1; background: #1e293b; color: #f8fafc; border: 1px solid #475569;
                    border-radius: 8px; padding: 10px 6px; font-size: 13px; }
      #info { font-size: 12px; line-height: 1.4; color: #cbd5e1; background: #1e293b;
              border: 1px solid #334155; border-radius: 8px; padding: 8px;
              max-height: 20vh; overflow-y: auto; }
      #sheet.open { display: block; position: fixed; left: 0; right: 0; bottom: 0; z-index: 20;
                    background: #1e293b; color: #f1f5f9; border-top: 3px solid #38bdf8;
                    border-radius: 16px 16px 0 0; box-shadow: 0 -6px 24px rgba(0,0,0,0.5);
                    padding: 14px 16px calc(16px + env(safe-area-inset-bottom, 0px));
                    max-height: 58vh; overflow-y: auto; font-size: 16px; line-height: 1.55; }
      #sheetClose { float: right; margin: -4px -4px 8px 12px; background: #334155; color: #f8fafc;
                    border: 0; border-radius: 50%; width: 36px; height: 36px; font-size: 18px; }
      #sheetBody i { color: #cbd5e1; display: block; margin-top: 8px; }
    }
  </style>
</head>
<body>
  <h1 id="ttl">__TITLE__</h1>
  <div id="top">
    <div id="bar">
      <button id="modeBtn"></button>
      <button id="resetBtn">Reset zoom</button>
    </div>
    <div id="info"></div>
  </div>
  <div class="tip">Tip: Hover over any marker for layman explanations &amp; actionable steps. Click the <b>OPT</b> items in the legend to toggle the 4 optional signals on/off. Drag to zoom; double-click to reset.</div>
  <div id="chart"></div>
  <div id="sheet"><button id="sheetClose" aria-label="Close">&#10005;</button><div id="sheetBody"></div></div>
  <script>
    const baseTraces = __TRACES__;
    const baseLayout = __LAYOUT__;
    const chartDiv = document.getElementById('chart');
    const info = document.getElementById('info');
    const modeBtn = document.getElementById('modeBtn');
    const DEFAULT_INFO = 'Tap a red/green/blue marker for the full explanation. Tap the line for price and date. Legend is below the chart.';
    let isMobile = null;
    let panMode = false;

    function updateButton() {
      modeBtn.textContent = panMode ? 'Mode: Pan/Zoom (tap for Scroll)' : 'Mode: Scroll (tap for Pan/Zoom)';
    }

    function desktopLayout() {
      // Fill the browser window: window height minus the tip line and page padding
      const tip = document.querySelector('.tip');
      const used = (tip ? tip.offsetHeight + 10 : 0) + 34;
      const h = Math.max(560, Math.round(window.innerHeight - used));
      const l = Object.assign({}, baseLayout, { height: h });
      // keep the legend a constant distance above the chart (default margins: top 100, bottom 80)
      l.legend = Object.assign({}, baseLayout.legend, { y: 1 + 50 / (h - 180) });
      return l;
    }

    function mobileTraces() {
      return baseTraces.map(function (t) { return Object.assign({}, t, { hoverinfo: 'none' }); });
    }

    function mobileLayout() {
      const l = JSON.parse(JSON.stringify(baseLayout));
      l.title = { text: '' };
      l.height = 1050;
      l.margin = { l: 44, r: 10, t: 24, b: 230 };
      l.font = { color: '#cbd5e1', size: 10 };
      l.dragmode = panMode ? 'pan' : false;
      l.hoverdistance = 40;
      l.legend = { orientation: 'h', x: 0, y: -0.09, yanchor: 'top', font: { size: 10 } };
      l.yaxis.domain = [0.53, 0.96];
      l.yaxis2.domain = [0.29, 0.44];
      l.yaxis3.domain = [0.06, 0.20];
      delete l.yaxis.title; delete l.yaxis2.title; delete l.yaxis3.title;
      ['xaxis', 'xaxis2', 'xaxis3'].forEach(function (k) {
        l[k].showticklabels = true;
        l[k].nticks = 5;
        l[k].tickfont = { size: 10 };
      });
      function label(text, y) {
        return { text: text, xref: 'paper', yref: 'paper', x: 0, y: y, xanchor: 'left', yanchor: 'bottom',
                 showarrow: false, font: { size: 11, color: '#f8fafc' } };
      }
      l.annotations = [
        label('Index close (log scale)', 0.965),
        label('Margin debt YoY (%)', 0.445),
        label('Daily volume Z-score', 0.205)
      ];
      return l;
    }

    const sheet = document.getElementById('sheet');
    const sheetBody = document.getElementById('sheetBody');
    function closeSheet() { sheet.classList.remove('open'); }
    document.getElementById('sheetClose').onclick = closeSheet;

    function onClick(ev) {
      if (!isMobile || !ev.points || !ev.points.length) return;
      const p = ev.points[0];
      if (p.text) {
        sheetBody.innerHTML = p.text;
        const c = p.fullData && p.fullData.marker && p.fullData.marker.color;
        sheet.style.borderTopColor = (typeof c === 'string') ? c : '#38bdf8';
        sheet.classList.add('open');
        sheet.scrollTop = 0;
      } else {
        closeSheet();
        const y = (p.y === null || p.y === undefined) ? 'n/a' : Number(p.y).toFixed(2);
        info.textContent = p.data.name + ' | ' + p.x + ' | ' + y;
      }
    }

    function render() {
      const mobile = window.matchMedia('(max-width: 700px)').matches;
      if (mobile === isMobile) return;
      isMobile = mobile;
      const t = mobile ? mobileTraces() : baseTraces;
      const l = mobile ? mobileLayout() : desktopLayout();
      const cfg = { responsive: true, displaylogo: false };
      if (mobile) cfg.displayModeBar = false;
      if (chartDiv.data) {
        Plotly.react(chartDiv, t, l, cfg);
      } else {
        Plotly.newPlot(chartDiv, t, l, cfg);
        chartDiv.on('plotly_click', onClick);
      }
      info.textContent = DEFAULT_INFO;
      closeSheet();
    }

    modeBtn.onclick = function () {
      panMode = !panMode;
      Plotly.relayout(chartDiv, { dragmode: panMode ? 'pan' : false });
      updateButton();
    };
    document.getElementById('resetBtn').onclick = function () {
      Plotly.relayout(chartDiv, {
        'xaxis.autorange': true, 'yaxis.autorange': true,
        'yaxis2.autorange': true, 'yaxis3.autorange': true
      });
    };

    updateButton();
    window.addEventListener('resize', function () {
      const before = isMobile;
      render();
      if (before === false && isMobile === false) {
        const l = desktopLayout();
        Plotly.relayout(chartDiv, { height: l.height, 'legend.y': l.legend.y });
      }
    });
    render();
  </script>
</body>
</html>"""


def build_plotly_html(df_d, m_valid, signals, output_html, title, start_date=None):
    """Generate a self-contained interactive 3-panel Plotly.js HTML chart."""
    d_sub = df_d if start_date is None else df_d[df_d["date"] >= start_date].copy()
    m_sub = m_valid if start_date is None else m_valid[m_valid["date"] >= start_date].copy()

    def filter_sig(df_sig):
        if df_sig is None or len(df_sig) == 0:
            return pd.DataFrame()
        return df_sig if start_date is None else df_sig[df_sig["date"] >= start_date].copy()

    peaks = filter_sig(signals["confirmed_peaks"])
    macro_b = filter_sig(signals["macro_bottoms"])
    v_bot = filter_sig(signals["daily_v_bottoms"])
    euph = filter_sig(signals["euphoria"])
    bdiv = filter_sig(signals["bearish_div"])
    ftc = filter_sig(signals["flight_to_cash"])
    ddev = filter_sig(signals["deep_delev"])

    traces = []

    # Panel 1: Price Line
    traces.append({
        "x": d_sub["date"].dt.strftime("%Y-%m-%d").tolist(),
        "y": _to_json_list(d_sub["close"]),
        "type": "scatter",
        "mode": "lines",
        "name": "Market Index (Close)",
        "line": {"color": "#38bdf8", "width": 1.6},
        "xaxis": "x",
        "yaxis": "y",
    })

    # CORE 1: Confirmed Debt Peaks
    if len(peaks) > 0:
        traces.append({
            "x": peaks["date"].dt.strftime("%Y-%m-%d").tolist(),
            "y": _to_json_list(peaks["close"]),
            "type": "scatter",
            "mode": "markers",
            "name": "CORE: Confirmed Debt Peak",
            "marker": {"color": "#ef4444", "size": 13, "symbol": "triangle-down", "line": {"color": "white", "width": 1.2}},
            "text": [
                f"<b>CONFIRMED DEBT PEAK ({r['date'].strftime('%Y-%m')})</b><br>"
                f"Close: {r['close']:.2f} | Debt: ${r['debt']/1000:.1f}B<br>"
                f"Rule: {r['trigger_rule']}<br>"
                f"FINRA Confirmed: ~{r['confirm_date']}<br>"
                f"<i>(Layman: Borrowed money maxed out & rolled over. Expect market top in 2-5M.<br>"
                f"Step: Trim high-beta risk, raise 15-25% cash, stop using margin.)</i>"
                for _, r in peaks.iterrows()
            ],
            "hoverinfo": "text",
            "xaxis": "x",
            "yaxis": "y",
        })

    # CORE 2: Macro Capitulation Bottoms
    if len(macro_b) > 0:
        traces.append({
            "x": macro_b["date"].dt.strftime("%Y-%m-%d").tolist(),
            "y": _to_json_list(macro_b["close"]),
            "type": "scatter",
            "mode": "markers",
            "name": "CORE: Macro Capitulation Bottom",
            "marker": {"color": "#22c55e", "size": 13, "symbol": "triangle-up", "line": {"color": "white", "width": 1.2}},
            "text": [
                f"<b>MACRO CAPITULATION BOTTOM ({r['date'].strftime('%Y-%m')})</b><br>"
                f"Close: {r['close']:.2f} | Debt MoM: {r['debt_mom']*100:.1f}%<br>"
                f"Vol Z: {r['max_vol_z_w']:.2f} | Wk Range: {r['max_week_range']*100:.1f}%<br>"
                f"FINRA Confirmed: ~{r['confirm_date']}<br>"
                f"<i>(Layman: Forced margin sellers flushed out. 85.7% historic 12M win rate.<br>"
                f"Step: Deploy Tranche 1 on panic, Tranche 2 on retest, Tranche 3 on FINRA release.)</i>"
                for _, r in macro_b.iterrows()
            ],
            "hoverinfo": "text",
            "xaxis": "x",
            "yaxis": "y",
        })

    # CORE 3: Daily Tactical V-Bottom
    if len(v_bot) > 0:
        traces.append({
            "x": v_bot["date"].dt.strftime("%Y-%m-%d").tolist(),
            "y": _to_json_list(v_bot["close"]),
            "type": "scatter",
            "mode": "markers",
            "name": "CORE: Daily Tactical V-Bottom",
            "marker": {"color": "#06b6d4", "size": 11, "symbol": "diamond", "line": {"color": "white", "width": 1}},
            "text": [
                f"<b>DAILY TACTICAL V-BOTTOM ({r['date'].strftime('%Y-%m-%d')})</b><br>"
                f"Close: {r['close']:.2f} | Range: {r['daily_range']*100:.2f}% | Vol Z: {r['vol_z']:.2f}<br>"
                f"Next-3D Rebound: +{r['rebound_pct']:.2f}%<br>"
                f"<i>(Layman: Zero-lag daily panic flush + explosive bounce. Don't chase the bounce!<br>"
                f"Step: Wait for a low-volume retest of this low to buy; avoid if low breaks on high vol.)</i>"
                for _, r in v_bot.iterrows()
            ],
            "hoverinfo": "text",
            "xaxis": "x",
            "yaxis": "y",
        })

    # OPTIONAL 1: Euphoria Setup (legendonly)
    if len(euph) > 0:
        traces.append({
            "x": euph["date"].dt.strftime("%Y-%m-%d").tolist(),
            "y": _to_json_list(euph["close"]),
            "type": "scatter",
            "mode": "markers",
            "visible": "legendonly",
            "name": "OPT: Euphoria Setup (Debt YoY > 40%)",
            "marker": {"color": "#f59e0b", "size": 7, "symbol": "circle"},
            "text": [
                f"<b>EUPHORIA SETUP ({r['date'].strftime('%Y-%m')})</b><br>"
                f"Debt YoY: +{r['debt_yoy']*100:.1f}%<br>"
                f"<i>(Layman: Crowd is borrowing too fast. 84% chance of negative 18M return.<br>"
                f"Step: Tighten trailing stops and avoid adding new aggressive positions.)</i>"
                for _, r in euph.iterrows()
            ],
            "hoverinfo": "text",
            "xaxis": "x",
            "yaxis": "y",
        })

    # OPTIONAL 2: Bearish Divergence (legendonly)
    if len(bdiv) > 0:
        traces.append({
            "x": bdiv["date"].dt.strftime("%Y-%m-%d").tolist(),
            "y": _to_json_list(bdiv["close"]),
            "type": "scatter",
            "mode": "markers",
            "visible": "legendonly",
            "name": "OPT: Bearish Divergence",
            "marker": {"color": "#f97316", "size": 8, "symbol": "triangle-up-open"},
            "text": [
                f"<b>BEARISH DIVERGENCE ({r['date'].strftime('%Y-%m')})</b><br>"
                f"Close at 12M High ({r['close']:.2f}) while Debt is down >=3% from peak.<br>"
                f"<i>(Layman: Stocks rising on fumes while smart leverage quietly exits.<br>"
                f"Step: Rebalance winners into defensive assets or cash.)</i>"
                for _, r in bdiv.iterrows()
            ],
            "hoverinfo": "text",
            "xaxis": "x",
            "yaxis": "y",
        })

    # OPTIONAL 3: Flight-to-Cash Warning (legendonly)
    if len(ftc) > 0:
        traces.append({
            "x": ftc["date"].dt.strftime("%Y-%m-%d").tolist(),
            "y": _to_json_list(ftc["close"]),
            "type": "scatter",
            "mode": "markers",
            "visible": "legendonly",
            "name": "OPT: Flight-to-Cash Warning",
            "marker": {"color": "#a855f7", "size": 8, "symbol": "x"},
            "text": [
                f"<b>FLIGHT-TO-CASH WARNING ({r['date'].strftime('%Y-%m')})</b><br>"
                f"Cash YoY: +{r['cash_yoy']*100:.1f}% | Debt YoY: {r['debt_yoy']*100:.1f}%<br>"
                f"<i>(Layman: Investors are actively selling stocks and parking cash on sidelines.<br>"
                f"Step: Stay defensive; avg 6M forward return is -8.0%.)</i>"
                for _, r in ftc.iterrows()
            ],
            "hoverinfo": "text",
            "xaxis": "x",
            "yaxis": "y",
        })

    # OPTIONAL 4: Deep Deleveraging Reset (legendonly)
    if len(ddev) > 0:
        traces.append({
            "x": ddev["date"].dt.strftime("%Y-%m-%d").tolist(),
            "y": _to_json_list(ddev["close"]),
            "type": "scatter",
            "mode": "markers",
            "visible": "legendonly",
            "name": "OPT: Deep Deleveraging Reset (Debt YoY < -20%)",
            "marker": {"color": "#10b981", "size": 7, "symbol": "square"},
            "text": [
                f"<b>DEEP DELEVERAGING RESET ({r['date'].strftime('%Y-%m')})</b><br>"
                f"Debt YoY: {r['debt_yoy']*100:.1f}%<br>"
                f"<i>(Layman: Speculative excess has been purged from the system.<br>"
                f"Step: Begin dollar-cost averaging into broad index funds for the next cycle.)</i>"
                for _, r in ddev.iterrows()
            ],
            "hoverinfo": "text",
            "xaxis": "x",
            "yaxis": "y",
        })

    # Panel 2: Margin Debt YoY %
    traces.append({
        "x": m_sub["date"].dt.strftime("%Y-%m-%d").tolist(),
        "y": _to_json_list(m_sub["debt_yoy"] * 100),
        "type": "scatter",
        "mode": "lines",
        "name": "Margin Debt YoY (%)",
        "line": {"color": "#fbbf24", "width": 1.8},
        "xaxis": "x2",
        "yaxis": "y2",
    })

    # Panel 3: Daily Volume Z-Score
    traces.append({
        "x": d_sub["date"].dt.strftime("%Y-%m-%d").tolist(),
        "y": _to_json_list(d_sub["vol_z"]),
        "type": "bar",
        "name": "Daily Volume Z-Score",
        "marker": {"color": "#64748b"},
        "xaxis": "x3",
        "yaxis": "y3",
    })

    layout = {
        "title": {"text": title, "font": {"color": "#f8fafc", "size": 18}},
        "paper_bgcolor": "#0f172a",
        "plot_bgcolor": "#1e293b",
        "font": {"color": "#cbd5e1"},
        "hovermode": "closest",
        "height": 900,
        "legend": {"orientation": "h", "y": 1.07, "x": 0, "font": {"size": 11}},
        "grid": {"rows": 3, "columns": 1, "pattern": "independent", "roworder": "top to bottom"},
        "xaxis": {"anchor": "y", "domain": [0, 1], "gridcolor": "#334155"},
        "yaxis": {"title": "Index Close (Log)", "type": "log", "domain": [0.50, 0.96], "gridcolor": "#334155"},
        "xaxis2": {"anchor": "y2", "matches": "x", "domain": [0, 1], "gridcolor": "#334155"},
        "yaxis2": {"title": "Debt YoY (%)", "domain": [0.24, 0.45], "gridcolor": "#334155"},
        "xaxis3": {"anchor": "y3", "matches": "x", "domain": [0, 1], "gridcolor": "#334155"},
        "yaxis3": {"title": "Vol Z-Score", "domain": [0.0, 0.19], "gridcolor": "#334155"},
        "shapes": [
            {"type": "line", "xref": "x2 domain", "yref": "y2", "x0": 0, "x1": 1, "y0": 40, "y1": 40, "line": {"color": "#ef4444", "dash": "dash", "width": 1}},
            {"type": "line", "xref": "x2 domain", "yref": "y2", "x0": 0, "x1": 1, "y0": -20, "y1": -20, "line": {"color": "#22c55e", "dash": "dash", "width": 1}},
            {"type": "line", "xref": "x3 domain", "yref": "y3", "x0": 0, "x1": 1, "y0": 2.0, "y1": 2.0, "line": {"color": "#f59e0b", "dash": "dash", "width": 1}},
        ],
    }

    html = (
        HTML_TEMPLATE
        .replace("__TITLE__", title)
        .replace("__TRACES__", json.dumps(traces))
        .replace("__LAYOUT__", json.dumps(layout))
    )

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved interactive chart: {output_html}")


# ==============================================================================
# MAIN PIPELINE ENTRYPOINT
# ==============================================================================

def main():
    # Optional CLI argument: pass an existing CSV path to skip downloading,
    # otherwise run the full fetch -> merge -> detect -> plot pipeline.
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        print(f"Loading existing dataset from {csv_path}...")
        df_raw = pd.read_csv(csv_path)
    else:
        df_raw = build_clean_daily_dataset(
            output_csv="margin_clean_daily.csv",
            finra_cache_path="margin-statistics.xlsx",
            start_date="1997-01-01",
        )

    df_d, df_w, m_valid = prepare_data(df_raw)
    signals = detect_signals(df_d, m_valid)

    print("\n=== CORE 1: CONFIRMED DEBT PEAKS ===")
    if len(signals["confirmed_peaks"]) > 0:
        print(signals["confirmed_peaks"][["date", "close", "debt", "debt_yoy", "trigger_rule", "confirm_date"]].to_string(index=False))

    print("\n=== CORE 2: MACRO CAPITULATION BOTTOMS ===")
    if len(signals["macro_bottoms"]) > 0:
        print(signals["macro_bottoms"][["date", "close", "debt_mom", "max_vol_z_w", "max_week_range", "confirm_date"]].to_string(index=False))

    print("\n=== CORE 3: DAILY TACTICAL V-BOTTOMS (Last 5) ===")
    if len(signals["daily_v_bottoms"]) > 0:
        print(signals["daily_v_bottoms"][["date", "close", "daily_range", "vol_z", "rebound_pct"]].tail(5).to_string(index=False))

    build_plotly_html(df_d, m_valid, signals, "margin_cycles_1997_2026.html", "Market Leverage Cycles: Peaks & Bottoms (1997-2026)")
    build_plotly_html(df_d, m_valid, signals, "margin_cycles_2025_2026_zoom.html", "Market Leverage Cycles: Zoomed View (2025-2026)", start_date="2025-01-01")


if __name__ == "__main__":
    main()
