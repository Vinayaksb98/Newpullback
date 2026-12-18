import io
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests

st.set_page_config(page_title="NSE Nifty 500 A-Then-B Scanner", page_icon="📈", layout="wide")
st.title("📈 NSE Nifty 500 — A Then B Momentum Scanner")
st.caption("Daily timeframe | Level A: 50-candle breakout | Level B: confirmed pullback within 30 candles")

IST = ZoneInfo("Asia/Kolkata")
NIFTY500_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://raw.githubusercontent.com/ashutosh1412/Nifty-500-Stock-List/main/Nifty500.csv",
]

@st.cache_data(ttl=86400, show_spinner=False)
def load_nifty500():
    headers = {"User-Agent": "Mozilla/5.0"}
    errors = []
    for url in NIFTY500_URLS:
        try:
            response = requests.get(url, headers=headers, timeout=25)
            response.raise_for_status()
            df = pd.read_csv(io.StringIO(response.text))
            symbol_col = next((c for c in df.columns if c.strip().lower() in ("symbol", "ticker")), None)
            if symbol_col is None:
                continue
            symbols = (
                df[symbol_col].astype(str).str.strip().str.upper()
                .replace({"NAN": ""}).loc[lambda x: x.ne("")]
                .drop_duplicates().tolist()
            )
            if len(symbols) >= 450:
                return [s if s.endswith(".NS") else f"{s}.NS" for s in symbols], url
            errors.append(f"{url}: only {len(symbols)} symbols")
        except Exception as e:
            errors.append(f"{url}: {e}")
    raise RuntimeError("Could not load the full Nifty 500 constituent list. " + " | ".join(errors))

def clean_yf_frame(data, ticker):
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        # yfinance may return (field, ticker) or (ticker, field)
        if ticker in data.columns.get_level_values(-1):
            data = data.xs(ticker, axis=1, level=-1)
        elif ticker in data.columns.get_level_values(0):
            data = data.xs(ticker, axis=1, level=0)
        else:
            data.columns = data.columns.get_level_values(0)
    data = data.copy()
    data.columns = [str(c).title() for c in data.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in data.columns for c in needed):
        return pd.DataFrame()
    data = data[needed].dropna(subset=["Open", "High", "Low", "Close"])
    return data

@st.cache_data(ttl=900, show_spinner=False)
def download_history(tickers, period="18mo"):
    # Batch download, then split into individual ticker frames.
    result = {}
    batch_size = 50
    for start in range(0, len(tickers), batch_size):
        batch = tickers[start:start + batch_size]
        raw = yf.download(
            tickers=batch, period=period, interval="1d",
            auto_adjust=False, group_by="ticker", threads=True,
            progress=False, actions=False
        )
        if raw is None or raw.empty:
            continue
        for ticker in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if ticker in raw.columns.get_level_values(0):
                        frame = raw[ticker].copy()
                    elif ticker in raw.columns.get_level_values(1):
                        frame = raw.xs(ticker, axis=1, level=1).copy()
                    else:
                        continue
                else:
                    if len(batch) != 1:
                        continue
                    frame = raw.copy()
                frame.columns = [str(c).title() for c in frame.columns]
                cols = ["Open", "High", "Low", "Close", "Volume"]
                if all(c in frame.columns for c in cols):
                    result[ticker] = frame[cols].dropna(subset=["Open", "High", "Low", "Close"])
            except Exception:
                continue
        time.sleep(0.15)
    return result

def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()

def rsi_calc(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def stochastic_k(df, n=8):
    lowest = df["Low"].rolling(n, min_periods=n).min()
    highest = df["High"].rolling(n, min_periods=n).max()
    denom = (highest - lowest).replace(0, np.nan)
    return 100 * (df["Close"] - lowest) / denom

def macd_calc(close, fast=8, slow=17, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, sig

def _extract_close_series(raw, symbol):
    """Normalize yfinance Close output to a one-dimensional pandas Series."""
    if raw is None or raw.empty:
        return pd.Series(dtype="float64")

    close_obj = None

    if isinstance(raw.columns, pd.MultiIndex):
        # Newer yfinance may return either (Price, Ticker) or (Ticker, Price).
        for level in range(raw.columns.nlevels):
            labels = [str(x).strip().lower() for x in raw.columns.get_level_values(level)]
            if "close" in labels:
                close_obj = raw.xs(
                    next(x for x in raw.columns.get_level_values(level) if str(x).strip().lower() == "close"),
                    axis=1, level=level, drop_level=True
                )
                break
    else:
        close_col = next((c for c in raw.columns if str(c).strip().lower() == "close"), None)
        if close_col is not None:
            close_obj = raw[close_col]

    if close_obj is None:
        return pd.Series(dtype="float64")

    # xs/column selection can return a DataFrame for single-ticker MultiIndex data.
    if isinstance(close_obj, pd.DataFrame):
        if close_obj.empty:
            return pd.Series(dtype="float64")
        close_obj = close_obj.iloc[:, 0]

    close = pd.to_numeric(close_obj, errors="coerce").dropna()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close.name = symbol
    return close


def benchmark_frame(ticker, period="18mo", fallback_tickers=None):
    """Download benchmark data robustly across yfinance flat/MultiIndex formats."""
    candidates = []
    for candidate in [ticker] + list(fallback_tickers or []):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    errors = []
    for symbol in candidates:
        try:
            # multi_level_index=False avoids the common single-ticker MultiIndex case.
            raw = yf.download(
                tickers=symbol,
                period=period,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
                group_by="column",
                multi_level_index=False,
            )
            close = _extract_close_series(raw, symbol)

            # Fallback to Ticker.history if download returned an unexpected structure.
            if len(close) < 60:
                history = yf.Ticker(symbol).history(
                    period=period, interval="1d", auto_adjust=False
                )
                history_close = _extract_close_series(history, symbol)
                if len(history_close) > len(close):
                    close = history_close

            if len(close) < 60:
                errors.append(f"{symbol}: insufficient/empty daily history ({len(close)} rows)")
                continue

            return close

        except Exception as exc:
            errors.append(f"{symbol}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "Could not download benchmark daily data. Tried: " + "; ".join(errors)
        + ". Verify Yahoo Finance connectivity and retry."
    )

def build_market_regime(midcap_close, nifty_close):
    mid = pd.DataFrame({"Close": midcap_close})
    mid["EMA20"] = ema(mid["Close"], 20)
    mid["EMA50"] = ema(mid["Close"], 50)
    mid["Bull"] = (mid["Close"] > mid["EMA20"]) & (mid["EMA20"] > mid["EMA50"])
    ni = pd.DataFrame({"Close": nifty_close})
    ni["EMA20"] = ema(ni["Close"], 20)
    ni["EMA50"] = ema(ni["Close"], 50)
    ni["Bull"] = (ni["Close"] > ni["EMA20"]) & (ni["EMA20"] > ni["EMA50"])
    joined = pd.concat(
        [mid["Bull"].rename("MidBull"), ni["Bull"].rename("NiftyBull"),
         ni["Close"].rename("NiftyClose")], axis=1
    ).sort_index().ffill()
    # Corrected regime agreed earlier: Midcap 150 bullish AND Nifty above EMA50.
    nifty_ema50 = ema(nifty_close, 50).rename("NiftyEMA50")
    joined = joined.join(nifty_ema50, how="left").ffill()
    joined["MarketOK"] = joined["MidBull"].fillna(False) & (joined["NiftyClose"] > joined["NiftyEMA50"])
    return joined

def evaluate_stock(ticker, df, market):
    if df is None or len(df) < 260:
        return None
    d = df.copy().sort_index()
    d["EMA20"] = ema(d["Close"], 20)
    d["EMA50"] = ema(d["Close"], 50)
    d["EMA200"] = ema(d["Close"], 200)
    d["RSI14"] = rsi_calc(d["Close"], 14)
    d["VolAvg20"] = d["Volume"].shift(1).rolling(20, min_periods=20).mean()
    d["StochK8"] = stochastic_k(d, 8)
    d["MACD"], d["MACDSignal"] = macd_calc(d["Close"], 8, 17, 9)
    d["PrevHigh50"] = d["High"].shift(1).rolling(50, min_periods=50).max()
    d["BarsSinceA"] = np.nan

    m = market.reindex(d.index).ffill()
    d["MarketOK"] = m["MarketOK"].fillna(False)
    d["NiftyClose"] = m["NiftyClose"]
    d["NiftyClose22"] = m["NiftyClose"].shift(22)

    candle_range = d["High"] - d["Low"]
    a_strong = (candle_range > 0) & (d["Close"] > d["High"] - candle_range * 0.30) & (d["Close"] > d["Open"])
    a_macd = (d["MACD"] > 0) & (d["MACD"] > d["MACDSignal"]) & (d["MACD"] > d["MACD"].shift(1))
    a_stoch = d["StochK8"] > 70
    a_vol = d["Volume"] > d["VolAvg20"] * 1.5
    a_trend = (d["Close"] > d["EMA50"]) & (d["EMA50"] > d["EMA200"])
    a_level = (
        (d["Close"] > d["PrevHigh50"]) & a_strong & a_macd & a_stoch &
        a_vol & a_trend & d["MarketOK"]
    ).fillna(False)

    # bars_since_A is computed per bar; current-bar A cannot qualify as B.
    bars_since = []
    last_a = None
    for i, is_a in enumerate(a_level.tolist()):
        bars_since.append(np.nan if last_a is None else i - last_a)
        if is_a:
            last_a = i
    d["BarsSinceA"] = bars_since
    passed_a = d["BarsSinceA"].between(1, 30, inclusive="both")

    b_trend = (d["Close"] > d["EMA50"]) & (d["EMA50"] > d["EMA200"])
    stock_ret22 = d["Close"] / d["Close"].shift(22) - 1
    nifty_ret22 = d["NiftyClose"] / d["NiftyClose22"] - 1
    b_rs = stock_ret22 > nifty_ret22
    b_dist = (d["Low"] - d["EMA20"]) / d["EMA20"] * 100
    b_pullback = b_dist.between(-0.5, 2.5, inclusive="both")
    b_rsi = d["RSI14"].between(42, 55, inclusive="both")
    b_confirm = (d["Close"] > d["High"].shift(1)) & (d["Close"] > d["Open"])
    b_vol = d["Volume"] >= d["VolAvg20"] * 1.2

    b_level = b_trend & b_rs & b_pullback & b_rsi & b_confirm & b_vol & d["MarketOK"]
    final = passed_a & b_level.fillna(False)

    d["LevelA"] = a_level
    d["LevelB"] = b_level.fillna(False)
    d["FinalSignal"] = final.fillna(False)

    latest = d.iloc[-1]
    # Use last completed daily candle. Yahoo may include today's incomplete candle intraday.
    now_ist = datetime.now(IST)
    last_date = pd.Timestamp(d.index[-1])
    if last_date.tzinfo is not None:
        last_date = last_date.tz_convert(IST).tz_localize(None)
    # If today's candle is still forming, use the previous row.
    if last_date.date() == now_ist.date() and now_ist.hour < 16:
        if len(d) < 2:
            return None
        latest = d.iloc[-2]
        latest_date = d.index[-2]
    else:
        latest_date = d.index[-1]

    return {
        "Symbol": ticker.replace(".NS", ""),
        "Date": pd.Timestamp(latest_date).strftime("%Y-%m-%d"),
        "Signal": "B AFTER A" if bool(latest["FinalSignal"]) else ("A" if bool(latest["LevelA"]) else "—"),
        "Level A": bool(latest["LevelA"]),
        "Bars Since A": None if pd.isna(latest["BarsSinceA"]) else int(latest["BarsSinceA"]),
        "Close": round(float(latest["Close"]), 2),
        "RSI(14)": round(float(latest["RSI14"]), 2) if pd.notna(latest["RSI14"]) else None,
        "EMA20": round(float(latest["EMA20"]), 2) if pd.notna(latest["EMA20"]) else None,
        "EMA50": round(float(latest["EMA50"]), 2) if pd.notna(latest["EMA50"]) else None,
        "Volume / Avg20": round(float(latest["Volume"] / latest["VolAvg20"]), 2) if pd.notna(latest["VolAvg20"]) and latest["VolAvg20"] else None,
        "Entry": round(float(latest["Close"]), 2) if bool(latest["FinalSignal"]) else None,
    }

with st.sidebar:
    st.header("Scanner settings")
    st.caption("Midcap benchmark: MID150BEES.NS (Nifty Midcap 150 ETF proxy)")
    midcap_ticker = "MID150BEES.NS"
    nifty_ticker = "^NSEI"
    period = st.selectbox("Daily history", ["18mo", "2y"], index=0)
    show_a = st.checkbox("Show Level A candidates", value=True)
    run_scan = st.button("🚀 Scan Nifty 500", type="primary", use_container_width=True)
    st.caption("Level A lookback: 50 completed daily candles. A→B window: 1–30 completed daily candles.")

try:
    symbols, source_url = load_nifty500()
    st.caption(f"Universe loaded automatically: {len(symbols)} constituents | Source: {source_url}")
except Exception as e:
    st.error(str(e))
    st.info("The app intentionally does not ask you to upload a CSV. It retries the official and fallback constituent sources on the next run.")
    st.stop()

if run_scan:
    progress = st.progress(0, text="Loading benchmark data…")
    try:
        midcap = benchmark_frame(midcap_ticker, period, fallback_tickers=["NIFTYMIDCAP150.NS", "NIFTY_MIDCAP_150.NS"])
        nifty = benchmark_frame(nifty_ticker, period)
        market = build_market_regime(midcap, nifty)
    except Exception as e:
        st.error(f"Benchmark data error: {e}")
        st.info("Midcap regime data is fetched from MID150BEES.NS, the Nippon India ETF tracking the Nifty Midcap 150. If the error names a different ticker, Streamlit is still running an older app.py deployment.")
        st.stop()

    progress.progress(5, text="Downloading Nifty 500 daily data…")
    histories = download_history(tuple(symbols), period)
    if not histories:
        st.error("Yahoo Finance returned no stock history. Please retry later.")
        st.stop()

    rows = []
    total = len(histories)
    for i, (ticker, frame) in enumerate(histories.items(), start=1):
        try:
            row = evaluate_stock(ticker, frame, market)
            if row:
                rows.append(row)
        except Exception:
            continue
        if i % 10 == 0 or i == total:
            progress.progress(min(99, 5 + int(94 * i / total)), text=f"Evaluating {i}/{total} stocks…")

    result = pd.DataFrame(rows)
    progress.progress(100, text="Scan complete.")
    if result.empty:
        st.warning("No usable stock data returned. Check data provider availability and try again.")
    else:
        final_df = result[result["Signal"] == "B AFTER A"].copy()
        a_df = result[result["Signal"] == "A"].copy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Stocks with usable data", len(result))
        c2.metric("Level A today", len(a_df))
        c3.metric("Confirmed B after A today", len(final_df))
        st.subheader("✅ Final Level B signals")
        if final_df.empty:
            st.info("No stocks met every Level B condition today. This is a strict strategy; zero signals can be valid.")
        else:
            st.dataframe(final_df.sort_values(["RSI(14)", "Volume / Avg20"], ascending=[True, False]), use_container_width=True, hide_index=True)
            st.download_button("Download Level B CSV", final_df.to_csv(index=False).encode("utf-8"), "nifty500_level_b_signals.csv", "text/csv")
        if show_a:
            st.subheader("Level A breakout signals today")
            if a_df.empty:
                st.info("No new Level A breakouts today.")
            else:
                st.dataframe(a_df.sort_values("Volume / Avg20", ascending=False), use_container_width=True, hide_index=True)
                st.download_button("Download Level A CSV", a_df.to_csv(index=False).encode("utf-8"), "nifty500_level_a_signals.csv", "text/csv")
        st.subheader("All scanned stocks")
        st.dataframe(result.sort_values(["Signal", "Volume / Avg20"], ascending=[True, False]), use_container_width=True, hide_index=True)
        st.download_button("Download full scan CSV", result.to_csv(index=False).encode("utf-8"), "nifty500_full_scan.csv", "text/csv")
else:
    st.info("Click **Scan Nifty 500** to run the daily A-then-B scan.")
    st.markdown("""
    **Strategy rules preserved**
    - Level A: 50-day previous high breakout, strong bullish candle, MACD (8,17,9), Stochastic (8) > 70, volume > 1.5× prior 20-day average, EMA50 > EMA200.
    - Level B: EMA trend intact, 22-session relative strength vs Nifty 50, low-to-EMA20 distance from -0.5% to +2.5%, RSI 42–55, bullish close above previous high, volume ≥ 1.2× prior 20-day average.
    - Final signal: Level B occurs 1–30 daily candles after the most recent Level A.
    """)
