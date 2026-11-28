"""
Momentum & Volume Monitor  (5m intraday + 1h multi-day trend)
-------------------------------------------------------------
Run:  pip install streamlit yfinance pandas numpy altair requests lxml
      streamlit run ndx_momentum_monitor.py

Two timeframes, two jobs
------------------------
1h candles  -> TREND layer (intra-week context, ~6 months of history)
  p_fast  : Price / SMA(fast) - 1            short-term extension
  p_slow  : Price / SMA(slow) - 1            medium-term extension
  spread  : SMA(fast) / SMA(slow) - 1        trend alignment
  slope   : 6-bar % change of SMA(fast)      trend acceleration
  d_dist  : Price / daily SMA(n) - 1         higher-timeframe trend filter
  rs      : N-bar return minus benchmark     cross-sectional relative strength
  -> "Mom Z (1h)"

5m candles  -> TIMING layer (short-term intraday, ~60 days of history)
  p_fast  : Price / SMA(fast) - 1            (default 12 bars = 1h)
  p_slow  : Price / SMA(slow) - 1            (default 48 bars = 4h)
  spread  : SMA(fast) / SMA(slow) - 1
  slope   : 6-bar (30 min) % change of SMA(fast)
  vwap    : Price / session VWAP - 1         intraday fair-value anchor
  rs      : N-bar return minus benchmark     (default 36 bars = 3h)
  -> "Mom Z (5m)"

  Each factor is cross-sectionally z-scored (winsorised at +/-3), averaged and
  re-standardised. "Mom Z" is a weighted blend of the two (sidebar slider).

VOLUME (validation of price action, computed on both timeframes):
  RVOL (5m)  : current 5m-bar volume / (time-prorated) baseline 5m average volume.
  RVOL (1h)  : same idea on hourly bars.
  RVOL (day) : cumulative volume today / expected cumulative volume to this time (5m precision).
  CMF        : Chaikin Money Flow over K bars (close location within bar x volume).
  Up-Vol %   : share of volume traded in up bars (close > open) over K bars.
  Baseline = trailing N sessions, same intraday slot (or all slots).

SIGNALS (both layers must agree):
  Confirmed Long      : 1h trend up + 5m trend up + RVOL(day) >= thr + 5m CMF/Up-Vol buying
  Unconfirmed Long    : 1h trend up + 5m trend up, volume doesn't confirm
  Pullback in Uptrend : 1h trend up but 5m momentum negative (potential dip-buy setup)
  Bounce in Downtrend : 1h trend down but 5m momentum positive (potential fade setup)
  Unconfirmed / Confirmed Weakness : mirror of the long signals
"""

from datetime import datetime
from io import StringIO

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="NDX-100 Momentum Monitor", layout="wide", page_icon="📈")

NY = "America/New_York"
BENCH = "VOO"
HOURLY_PERIOD = "6mo"   # ~125 sessions of 1h bars -> enough for a daily SMA(50)
INTRA_PERIOD = "60d"    # Yahoo's maximum history for 5m bars
SLOPE_BARS = 6          # SMA slope lookback (bars) on both timeframes

# Fallback constituent list (verify against current index; use the Wikipedia refresh in the sidebar).
FALLBACK_NDX = list(dict.fromkeys("""
BTC-USD ETH-USD SOL-USD HYPE32196-USD NEAR-USD ONDO-USD ARB11841-USD AVAX-USD
COIN HOOD CRCL
IWM QQQ SPY IBIT
""".split()))

SIGNAL_COLORS = {
    "✅ Confirmed Long": "#16a34a",
    "⚠️ Unconfirmed Long": "#eab308",
    "🔄 Pullback in Uptrend": "#38bdf8",
    "Neutral": "#9ca3af",
    "↩️ Bounce in Downtrend": "#a78bfa",
    "⚠️ Unconfirmed Weakness": "#f97316",
    "🔻 Confirmed Weakness": "#dc2626",
}

H_FEATS = ["h_fast", "h_slow", "h_spread", "h_slope", "d_dist", "h_rs"]
M_FEATS = ["m_fast", "m_slow", "m_spread", "m_slope", "m_vwap", "m_rs"]


# ----------------------------------------------------------------------------
# Data layer
# ----------------------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def fetch_constituents():
    """Current Nasdaq-100 members scraped from Wikipedia (None on failure)."""
    try:
        html = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100",
                            headers={"User-Agent": "Mozilla/5.0"}, timeout=10).text
        for t in pd.read_html(StringIO(html)):
            for col in ("Ticker", "Symbol"):
                if col in t.columns and len(t) > 50:
                    return [s.strip().replace(".", "-") for s in t[col].astype(str)]
    except Exception:
        pass
    return None


def _download(tickers: tuple, interval: str, period: str):
    """One batched download, normalised to NY-time indexed OHLCV frames per ticker."""
    raw = yf.download(
        list(tickers),
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=True,
        prepost=False,
        threads=True,
        progress=False,
    )
    cols = ["Open", "High", "Low", "Close", "Volume"]
    out = {}
    for t in tickers:
        try:
            d = raw[t][cols].dropna(subset=["Close"]).copy()
        except (KeyError, TypeError):
            continue
        if d.empty:
            continue
        idx = d.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        d.index = idx.tz_convert(NY)
        d["Volume"] = d["Volume"].fillna(0)
        out[t] = d
    return out


@st.cache_data(ttl=60, show_spinner=False)
def load_hourly(tickers: tuple):
    return _download(tickers, "1h", HOURLY_PERIOD)


@st.cache_data(ttl=20, show_spinner=False)
def load_5m(tickers: tuple):
    return _download(tickers, "5m", INTRA_PERIOD)


# ----------------------------------------------------------------------------
# Analytics
# ----------------------------------------------------------------------------
def prep(df, bar_min):
    """Add session date and time-of-day slot (robust to missing bars)."""
    df = df.copy()
    df["date"] = df.index.date
    df["slot"] = (df.index.hour * 60 + df.index.minute) // bar_min
    return df


def bar_state(df, bar_min, basis):
    """Which bar to treat as 'current', and how much of it has elapsed."""
    last_pos = len(df) - 1
    ts = df.index[last_pos]
    end = ts + pd.Timedelta(minutes=bar_min)
    close = ts.normalize().replace(hour=16)
    if ts < close < end:          # equity bar straddling the 16:00 close
        end = close
    now = pd.Timestamp.now(tz=NY)
    live = bool(ts <= now < end)
    pos, frac = last_pos, 1.0
    if live:
        if basis == "Last completed bar":
            pos = max(last_pos - 1, 0)
        else:
            frac = float(np.clip((now - ts) / (end - ts), 0.10, 1.0))
    return pos, frac, live, ts


def volume_stats(df, pos, frac, same_slot, vol_days, win):
    """RVOL / CMF / Up-Vol for a prepped frame (works for any bar size)."""
    ref = df.iloc[pos]
    ref_date, slot = ref["date"], int(ref["slot"])

    dates = list(dict.fromkeys(df["date"]))
    prior = [d for d in dates if d < ref_date][-vol_days:]
    if not prior:
        return None
    pivot = (df[df["date"].isin(prior)]
             .groupby(["date", "slot"])["Volume"].sum().unstack())
    if pivot.empty:
        return None

    base_all = float(np.nanmean(pivot.values))
    base_slot = float(pivot[slot].mean()) if slot in pivot.columns else np.nan
    if np.isnan(base_slot):
        base_slot = base_all
    baseline = base_slot if same_slot else base_all

    vol_cur = float(ref["Volume"])
    rvol = vol_cur / (baseline * frac) if baseline > 0 else np.nan

    today_cum = float(df[(df["date"] == ref_date) & (df["slot"] <= slot)]["Volume"].sum())
    exp_prev = pivot.loc[:, pivot.columns < slot].sum(axis=1).mean() if slot > 0 else 0.0
    exp_prev = 0.0 if pd.isna(exp_prev) else float(exp_prev)
    exp_cum = exp_prev + frac * base_slot
    rvol_day = today_cum / exp_cum if exp_cum > 0 else np.nan

    w = df.iloc[max(0, pos - win + 1): pos + 1]
    hl = (w["High"] - w["Low"]).replace(0, np.nan)
    mfm = (((w["Close"] - w["Low"]) - (w["High"] - w["Close"])) / hl).fillna(0)
    tot_v = w["Volume"].sum()
    cmf = float((mfm * w["Volume"]).sum() / tot_v) if tot_v > 0 else np.nan
    upvol = float(w.loc[w["Close"] > w["Open"], "Volume"].sum() / tot_v * 100) if tot_v > 0 else np.nan

    return {"bar_vol": vol_cur, "baseline": baseline, "rvol": rvol,
            "rvol_day": rvol_day, "cmf": cmf, "upvol": upvol}


def analyze(ticker, hdf, mdf, bench_h_ret, bench_m_ret, p):
    if (len(hdf) < max(p["slow_h"], p["rs_h"]) + 10
            or len(mdf) < max(p["slow_m"], p["rs_m"]) + 10):
        return None

    # ---------------- 1h TREND layer ----------------
    h = prep(hdf, 60)
    hc = h["Close"]
    h_f = hc.rolling(p["fast_h"]).mean()
    h_s = hc.rolling(p["slow_h"]).mean()
    h_px = float(hc.iloc[-1])
    sma_d = h.groupby("date")["Close"].last().rolling(p["daily"]).mean().iloc[-1]
    h_rs = (h_px / hc.iloc[-1 - p["rs_h"]] - 1) - bench_h_ret
    h_slope = (h_f.iloc[-1] / h_f.iloc[-1 - SLOPE_BARS] - 1
               if len(h_f.dropna()) > SLOPE_BARS else np.nan)

    # ---------------- 5m TIMING layer ----------------
    m = prep(mdf, 5)
    mc = m["Close"]
    m_f = mc.rolling(p["fast_m"]).mean()
    m_s = mc.rolling(p["slow_m"]).mean()
    px = float(mc.iloc[-1])                       # freshest price
    m_rs = (px / mc.iloc[-1 - p["rs_m"]] - 1) - bench_m_ret
    m_slope = (m_f.iloc[-1] / m_f.iloc[-1 - SLOPE_BARS] - 1
               if len(m_f.dropna()) > SLOPE_BARS else np.nan)

    last_date = m["date"].iloc[-1]
    m_daily = m.groupby("date")["Close"].last()
    prev = m_daily[m_daily.index < last_date]
    chg = px / prev.iloc[-1] - 1 if len(prev) else np.nan

    sess = m[m["date"] == last_date]               # session VWAP (NY calendar day)
    sv = sess["Volume"].sum()
    vwap = (((sess["High"] + sess["Low"] + sess["Close"]) / 3 * sess["Volume"]).sum() / sv
            if sv > 0 else np.nan)

    # ---------------- volume on both timeframes ----------------
    pos_m, frac_m, live, ts_m = bar_state(m, 5, p["basis"])
    pos_h, frac_h, _, ts_h = bar_state(h, 60, p["basis"])
    vm = volume_stats(m, pos_m, frac_m, p["same_slot"], p["vol_days"], p["cmf_m"])
    vh = volume_stats(h, pos_h, frac_h, p["same_slot"], p["vol_days"], p["cmf_h"])
    if vm is None or vh is None:
        return None

    return {
        "Ticker": ticker,
        "Price": px,
        "Chg %": chg * 100,
        # 1h trend features
        "h_fast": (h_px / h_f.iloc[-1] - 1) * 100,
        "h_slow": (h_px / h_s.iloc[-1] - 1) * 100,
        "h_spread": (h_f.iloc[-1] / h_s.iloc[-1] - 1) * 100,
        "h_slope": h_slope * 100,
        "d_dist": (h_px / sma_d - 1) * 100 if pd.notna(sma_d) else np.nan,
        "h_rs": h_rs * 100,
        # 5m timing features
        "m_fast": (px / m_f.iloc[-1] - 1) * 100,
        "m_slow": (px / m_s.iloc[-1] - 1) * 100,
        "m_spread": (m_f.iloc[-1] / m_s.iloc[-1] - 1) * 100,
        "m_slope": m_slope * 100,
        "m_vwap": (px / vwap - 1) * 100 if pd.notna(vwap) else np.nan,
        "m_rs": m_rs * 100,
        # volume
        "Bar Vol (5m)": vm["bar_vol"],
        "Avg Vol (5m)": vm["baseline"],
        "RVOL (5m)": vm["rvol"],
        "RVOL (day)": vm["rvol_day"],
        "CMF (5m)": vm["cmf"],
        "Up-Vol % (5m)": vm["upvol"],
        "Bar Vol (1h)": vh["bar_vol"],
        "Avg Vol (1h)": vh["baseline"],
        "RVOL (1h)": vh["rvol"],
        "CMF (1h)": vh["cmf"],
        "Up-Vol % (1h)": vh["upvol"],
        # trend flags
        "trend_up_h": bool(h_px > h_f.iloc[-1] > h_s.iloc[-1]),
        "trend_dn_h": bool(h_px < h_f.iloc[-1] < h_s.iloc[-1]),
        "trend_up_m": bool(px > m_f.iloc[-1] > m_s.iloc[-1]),
        "trend_dn_m": bool(px < m_f.iloc[-1] < m_s.iloc[-1]),
        "live": live,
        "last_bar": ts_m,
        "last_bar_h": ts_h,
    }


def zscore(df, feats):
    Z = (df[feats] - df[feats].mean()) / df[feats].std(ddof=0).replace(0, np.nan)
    raw = Z.clip(-3, 3).mean(axis=1, skipna=True)
    return (raw - raw.mean()) / raw.std(ddof=0)


def build_table(hdata, mdata, p):
    bh, bm = hdata.get(BENCH), mdata.get(BENCH)
    if bh is None or bm is None or len(bh) <= p["rs_h"] + 1 or len(bm) <= p["rs_m"] + 1:
        return None
    bench_h = bh["Close"].iloc[-1] / bh["Close"].iloc[-1 - p["rs_h"]] - 1
    bench_m = bm["Close"].iloc[-1] / bm["Close"].iloc[-1 - p["rs_m"]] - 1

    rows = []
    for t, hd in hdata.items():
        if t == BENCH or t not in mdata:
            continue
        r = analyze(t, hd, mdata[t], bench_h, bench_m, p)
        if r is not None:
            rows.append(r)
    if not rows:
        return None
    df = pd.DataFrame(rows)

    df["Mom Z (1h)"] = zscore(df, H_FEATS)
    df["Mom Z (5m)"] = zscore(df, M_FEATS)
    w = p["w5"]
    blend = w * df["Mom Z (5m)"] + (1 - w) * df["Mom Z (1h)"]
    df["Mom Z"] = (blend - blend.mean()) / blend.std(ddof=0)

    vol_ok = df["RVOL (day)"] >= p["rvol_thr"]
    buy = (df["CMF (5m)"] > 0) & (df["Up-Vol % (5m)"] > 50)
    sell = (df["CMF (5m)"] < 0) & (df["Up-Vol % (5m)"] < 50)

    wk_up = (df["Mom Z (1h)"] > 0) & df["trend_up_h"]
    wk_dn = (df["Mom Z (1h)"] < 0) & df["trend_dn_h"]
    id_up = (df["Mom Z (5m)"] > 0) & df["trend_up_m"]
    id_dn = (df["Mom Z (5m)"] < 0) & df["trend_dn_m"]

    df["Signal"] = np.select(
        [wk_up & id_up & vol_ok & buy,
         wk_up & id_up,
         wk_dn & id_dn & vol_ok & sell,
         wk_dn & id_dn,
         wk_up & (df["Mom Z (5m)"] < 0),
         wk_dn & (df["Mom Z (5m)"] > 0)],
        ["✅ Confirmed Long",
         "⚠️ Unconfirmed Long",
         "🔻 Confirmed Weakness",
         "⚠️ Unconfirmed Weakness",
         "🔄 Pullback in Uptrend",
         "↩️ Bounce in Downtrend"],
        default="Neutral",
    )
    return df.sort_values("Mom Z", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def show_chart(ch):
    try:
        st.altair_chart(ch, width="stretch")
    except TypeError:
        st.altair_chart(ch, use_container_width=True)


RENAME = {
    "h_fast": "1h vs fast %", "h_slow": "1h vs slow %", "h_spread": "1h spread %",
    "h_slope": "1h slope %", "d_dist": "vs Daily SMA %", "h_rs": "1h RS %",
    "m_fast": "5m vs fast %", "m_slow": "5m vs slow %", "m_spread": "5m spread %",
    "m_slope": "5m slope %", "m_vwap": "vs VWAP %", "m_rs": "5m RS %",
}

COLCFG = {
    "Price": st.column_config.NumberColumn(format="$%.2f"),
    "Chg %": st.column_config.NumberColumn(format="%+.2f%%"),
}
for c in ["Mom Z", "Mom Z (5m)", "Mom Z (1h)", "CMF (5m)", "CMF (1h)"]:
    COLCFG[c] = st.column_config.NumberColumn(format="%+.2f")
for c in RENAME.values():
    COLCFG[c] = st.column_config.NumberColumn(format="%+.2f%%")
for c in ["RVOL (5m)", "RVOL (1h)", "RVOL (day)"]:
    COLCFG[c] = st.column_config.NumberColumn(format="%.2fx")
for c in ["Up-Vol % (5m)", "Up-Vol % (1h)"]:
    COLCFG[c] = st.column_config.NumberColumn(format="%.0f%%")
for c in ["Bar Vol (5m)", "Avg Vol (5m)", "Bar Vol (1h)", "Avg Vol (1h)"]:
    COLCFG[c] = st.column_config.NumberColumn(format="%d")


def drilldown(df, label, fast, slow, tail, vwap=False):
    full = df.copy()
    full["SMA fast"] = full["Close"].rolling(fast).mean()
    full["SMA slow"] = full["Close"].rolling(slow).mean()
    series = ["Close", "SMA fast", "SMA slow"]
    colors = ["#e5e7eb", "#38bdf8", "#f59e0b"]
    if vwap:
        g = full.index.date
        pv = ((full["High"] + full["Low"] + full["Close"]) / 3) * full["Volume"]
        full["VWAP"] = pv.groupby(g).cumsum() / full["Volume"].groupby(g).cumsum().replace(0, np.nan)
        series.append("VWAP")
        colors.append("#c084fc")

    d = full.tail(tail).copy()
    d["bar"] = range(len(d))
    d["time"] = d.index.strftime("%m-%d %H:%M")
    long = d.melt(id_vars=["bar", "time"], value_vars=series,
                  var_name="series", value_name="value")
    price = (
        alt.Chart(long).mark_line().encode(
            x=alt.X("bar:Q", axis=None),
            y=alt.Y("value:Q", scale=alt.Scale(zero=False), title=f"Price ({label})"),
            color=alt.Color("series:N", scale=alt.Scale(domain=series, range=colors)),
            tooltip=["time", "series", alt.Tooltip("value:Q", format=".2f")],
        ).properties(height=260)
    )
    vol = (
        alt.Chart(d).mark_bar().encode(
            x=alt.X("bar:Q", title=f"{label} bars (most recent at right)"),
            y=alt.Y("Volume:Q", title="Volume"),
            color=alt.condition(alt.datum.Close >= alt.datum.Open, alt.value("#16a34a"), alt.value("#dc2626")),
            tooltip=["time", "Volume"],
        ).properties(height=110)
    )
    show_chart(alt.vconcat(price, vol).resolve_scale(x="shared"))


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.title("📈 Momentum & Volume Scan  ·  5m timing + 1h trend")

with st.sidebar:
    st.header("Universe")
    use_wiki = st.checkbox("Refresh constituents from Wikipedia", value=False,
                           help="~100 tickers x 60d of 5m bars is a heavy download.")

    st.header("Short-term (5m candles)")
    fast_m = st.number_input("Fast SMA (5m bars)", 3, 60, 12, help="12 bars = 1 hour")
    slow_m = st.number_input("Slow SMA (5m bars)", 10, 300, 48, help="48 bars = 4 hours")
    rs_m = st.number_input("Rel. strength lookback (5m bars)", 6, 288, 36, help="36 bars = 3 hours")

    st.header("Trend (1h candles)")
    fast_h = st.number_input("Fast SMA (hourly bars)", 5, 100, 20)
    slow_h = st.number_input("Slow SMA (hourly bars)", 10, 300, 50)
    daily = st.number_input("Daily SMA (sessions)", 10, 100, 50)
    rs_h = st.number_input("Rel. strength lookback (hourly bars, ~7/day)", 7, 140, 35)

    st.header("Scoring")
    w5 = st.slider("Blend weight: 5m timing vs 1h trend", 0.0, 1.0, 0.5, 0.05,
                   help="0 = pure 1h trend, 1 = pure 5m. Drives 'Mom Z' ranking.")
    z_thr = st.slider("Standout threshold (|Mom Z|)", 0.5, 3.0, 1.0, 0.1)

    st.header("Volume validation")
    basis = st.radio("Current-bar basis", ["Current bar (time-prorated)", "Last completed bar"])
    same_slot = st.checkbox("Baseline = same intraday slot", value=True,
                            help="Removes U-shaped intraday volume bias (open/close are naturally heavier).")
    vol_days = st.slider("Baseline lookback (sessions)", 5, 40, 20)
    rvol_min = st.slider("Min RVOL for volume list", 1.0, 5.0, 1.0, 0.1)
    rvol_thr = st.slider("RVOL (day) needed to confirm", 0.5, 3.0, 1.0, 0.1)
    cmf_m = st.slider("CMF / Up-Vol window (5m bars)", 6, 96, 24)
    cmf_h = st.slider("CMF / Up-Vol window (1h bars)", 7, 42, 14)

    st.header("Refresh")
    auto = st.checkbox("Auto-refresh", value=True)
    every = st.slider("Interval (seconds)", 30, 300, 60, 10)
    if st.button("Refresh now"):
        st.cache_data.clear()

params = dict(
    fast_m=int(fast_m), slow_m=int(slow_m), rs_m=int(rs_m), cmf_m=int(cmf_m),
    fast_h=int(fast_h), slow_h=int(slow_h), daily=int(daily), rs_h=int(rs_h), cmf_h=int(cmf_h),
    basis=basis, same_slot=same_slot, vol_days=vol_days, rvol_thr=rvol_thr, w5=float(w5),
)
if params["fast_m"] >= params["slow_m"] or params["fast_h"] >= params["slow_h"]:
    st.sidebar.error("Fast SMA must be shorter than slow SMA (on both timeframes).")
    st.stop()

universe = (fetch_constituents() if use_wiki else None) or FALLBACK_NDX


# ----------------------------------------------------------------------------
# Live dashboard (re-runs on a timer without re-running the sidebar)
# ----------------------------------------------------------------------------
def dashboard():
    with st.spinner("Pulling 1h and 5m bars from Yahoo Finance..."):
        tk = tuple(universe + [BENCH])
        hdata = load_hourly(tk)
        mdata = load_5m(tk)
    tbl = build_table(hdata, mdata, params) if hdata and mdata else None
    if tbl is None or tbl.empty:
        st.error("No data returned (rate-limited, offline, or benchmark missing). Try again shortly.")
        return

    live = bool(tbl["live"].mean() > 0.5)
    status = "🟢 Live session" if live else "⚪ Market closed - showing last session"
    st.caption(f"{status}  |  last 5m bar: {tbl['last_bar'].max():%Y-%m-%d %H:%M} ET  |  "
               f"last 1h bar: {tbl['last_bar_h'].max():%Y-%m-%d %H:%M} ET  |  "
               f"refreshed {datetime.now():%H:%M:%S}  |  {len(tbl)} tickers  |  "
               f"RS is measured vs {BENCH}  |  Yahoo data may be delayed ~15 min")

    above_vol = tbl[tbl["RVOL (5m)"] > rvol_min]
    c = st.columns(6)
    c[0].metric("Above 5m fast SMA", f"{(tbl['m_fast'] > 0).mean():.0%}")
    c[1].metric("Above 1h fast SMA", f"{(tbl['h_fast'] > 0).mean():.0%}")
    c[2].metric("Above daily SMA", f"{(tbl['d_dist'] > 0).mean():.0%}")
    c[3].metric("Confirmed longs", int((tbl["Signal"] == "✅ Confirmed Long").sum()))
    c[4].metric("Confirmed weakness", int((tbl["Signal"] == "🔻 Confirmed Weakness").sum()))
    c[5].metric("Above 5m avg vol", len(above_vol))

    disp = tbl.rename(columns=RENAME)
    mom_cols = ["Ticker", "Price", "Chg %", "Mom Z", "Mom Z (5m)", "Mom Z (1h)",
                "5m vs fast %", "5m vs slow %", "vs VWAP %", "5m RS %",
                "1h vs fast %", "1h spread %", "vs Daily SMA %", "1h RS %",
                "RVOL (day)", "CMF (5m)", "Up-Vol % (5m)", "Signal"]
    vol_cols = ["Ticker", "Price", "Chg %", "Bar Vol (5m)", "Avg Vol (5m)", "RVOL (5m)", "RVOL (1h)",
                "RVOL (day)", "CMF (5m)", "Up-Vol % (5m)", "CMF (1h)", "Up-Vol % (1h)",
                "Mom Z (5m)", "Mom Z (1h)", "Signal"]
    full_cols = (["Ticker", "Price", "Chg %", "Mom Z", "Mom Z (5m)", "Mom Z (1h)"]
                 + list(RENAME.values())
                 + ["Bar Vol (5m)", "Avg Vol (5m)", "RVOL (5m)", "RVOL (1h)", "RVOL (day)",
                    "CMF (5m)", "Up-Vol % (5m)", "CMF (1h)", "Up-Vol % (1h)", "Signal"])

    t1, t2, t3, t4 = st.tabs(["🏆 Momentum Standouts", "📊 Above Avg Volume",
                              "🔍 Ticker Drilldown", "🗂 Full Universe"])

    with t1:
        lead = disp[disp["Mom Z"] >= z_thr]
        lag = disp[disp["Mom Z"] <= -z_thr].sort_values("Mom Z")
        a, b = st.columns(2)
        with a:
            st.subheader(f"Leaders (Z >= {z_thr:.1f}) - {len(lead)}")
            show_df(lead[mom_cols], column_config=COLCFG)
        with b:
            st.subheader(f"Laggards (Z <= -{z_thr:.1f}) - {len(lag)}")
            show_df(lag[mom_cols], column_config=COLCFG)

        sig_scale = alt.Scale(domain=list(SIGNAL_COLORS), range=list(SIGNAL_COLORS.values()))
        left, right = st.columns(2)

        with left:
            st.subheader("Strength vs. volume support")
            sc = tbl.dropna(subset=["Mom Z", "RVOL (day)"])
            pts = alt.Chart(sc).mark_circle(size=90, opacity=0.85).encode(
                x=alt.X("Mom Z:Q", title="Blended Momentum Z"),
                y=alt.Y("RVOL (day):Q", title="Relative volume (day, time-adjusted)"),
                color=alt.Color("Signal:N", scale=sig_scale),
                tooltip=["Ticker", alt.Tooltip("Mom Z:Q", format="+.2f"),
                         alt.Tooltip("RVOL (day):Q", format=".2f"), "Signal"],
            )
            txt = alt.Chart(sc[sc["Mom Z"].abs() >= z_thr]).mark_text(
                dy=-9, fontSize=10, color="#d1d5db").encode(x="Mom Z:Q", y="RVOL (day):Q", text="Ticker")
            hr = alt.Chart(pd.DataFrame({"y": [rvol_thr]})).mark_rule(
                strokeDash=[4, 4], color="#6b7280").encode(y="y:Q")
            vr = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
                strokeDash=[4, 4], color="#6b7280").encode(x="x:Q")
            show_chart((pts + txt + hr + vr).properties(height=400).interactive())
            st.caption("Top-right = strong trend with volume support. Top-left = selling with volume. "
                       "Bottom-right = strength on thin volume (fade risk).")

        with right:
            st.subheader("1h trend vs. 5m timing")
            sc2 = tbl.dropna(subset=["Mom Z (1h)", "Mom Z (5m)"])
            pts2 = alt.Chart(sc2).mark_circle(size=90, opacity=0.85).encode(
                x=alt.X("Mom Z (1h):Q", title="1h trend Z (intra-week)"),
                y=alt.Y("Mom Z (5m):Q", title="5m momentum Z (intraday)"),
                color=alt.Color("Signal:N", scale=sig_scale),
                tooltip=["Ticker", alt.Tooltip("Mom Z (1h):Q", format="+.2f"),
                         alt.Tooltip("Mom Z (5m):Q", format="+.2f"), "Signal"],
            )
            txt2 = alt.Chart(sc2[sc2["Mom Z"].abs() >= z_thr]).mark_text(
                dy=-9, fontSize=10, color="#d1d5db").encode(
                x="Mom Z (1h):Q", y="Mom Z (5m):Q", text="Ticker")
            h0 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
                strokeDash=[4, 4], color="#6b7280").encode(y="y:Q")
            v0 = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
                strokeDash=[4, 4], color="#6b7280").encode(x="x:Q")
            show_chart((pts2 + txt2 + h0 + v0).properties(height=400).interactive())
            st.caption("Top-right = trend and timing aligned. Bottom-right = pullback inside an uptrend. "
                       "Top-left = bounce inside a downtrend. Bottom-left = aligned weakness.")

    with t2:
        basis_pick = st.radio("Volume basis", ["RVOL (5m)", "RVOL (1h)"], horizontal=True, key="volbasis")
        st.subheader(f"Stocks with current-bar volume above average ({basis_pick} > {rvol_min:.1f}x)")
        opts = list(SIGNAL_COLORS)
        pick = st.multiselect("Filter by signal", opts, default=opts, key="sigfilter")
        v = disp[(disp[basis_pick] > rvol_min) & disp["Signal"].isin(pick)] \
            .sort_values(basis_pick, ascending=False)
        show_df(v[vol_cols], column_config=COLCFG)
        st.caption(
            "Current-bar volume is compared with a time-prorated baseline so a half-finished bar is not "
            "penalised. Baseline = trailing sessions' average volume for the same intraday slot (sidebar). "
            "5m RVOL flags short bursts; 1h RVOL flags sustained participation."
        )

    with t3:
        sel = st.selectbox("Ticker", tbl["Ticker"].tolist(), key="dd_ticker")
        r = tbl[tbl["Ticker"] == sel].iloc[0]
        m = st.columns(6)
        m[0].metric("Price", f"${r['Price']:.2f}", f"{r['Chg %']:+.2f}%")
        m[1].metric("Mom Z (5m)", f"{r['Mom Z (5m)']:+.2f}")
        m[2].metric("Mom Z (1h)", f"{r['Mom Z (1h)']:+.2f}")
        m[3].metric("RVOL (5m)", f"{r['RVOL (5m)']:.2f}x")
        m[4].metric("CMF (5m)", f"{r['CMF (5m)']:+.2f}")
        m[5].metric("Signal", r["Signal"])
        st.subheader("5m - intraday timing (with session VWAP)")
        drilldown(mdata[sel], "5m", params["fast_m"], params["slow_m"], tail=200, vwap=True)
        st.subheader("1h - intra-week trend")
        drilldown(hdata[sel], "1h", params["fast_h"], params["slow_h"], tail=160)

    with t4:
        show_df(disp[full_cols], column_config=COLCFG)
        st.download_button("Download CSV",
                           disp.drop(columns=["last_bar", "last_bar_h"]).to_csv(index=False),
                           file_name=f"ndx_momentum_{datetime.now():%Y%m%d_%H%M}.csv", mime="text/csv")


if hasattr(st, "fragment"):
    st.fragment(run_every=(every if auto else None))(dashboard)()
else:
    dashboard()
    if auto:
        st.info("Upgrade Streamlit (>=1.37) for timer-based auto-refresh; use the browser refresh meanwhile.")
