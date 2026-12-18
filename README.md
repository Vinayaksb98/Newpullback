# NSE Nifty 500 A-Then-B Momentum Scanner — FINAL FIX

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit deployment
1. Extract this ZIP.
2. Replace the old repository files with these three files: `app.py`, `requirements.txt`, `README.md`.
3. Confirm the Streamlit app's Main file path is `app.py` (repository root).
4. In Streamlit Cloud, use **Reboot app** after committing the replacement.
5. The app automatically downloads the Nifty 500 constituent list; no CSV upload is required.

## Benchmark fix
This build does NOT use the invalid old Midcap symbol and has no editable benchmark field that can retain an old value.
- Midcap benchmark: `MID150BEES.NS` (Nippon India ETF tracking Nifty Midcap 150).
- Benchmark reader handles both flat and MultiIndex yfinance columns and never calls `.to_frame()` on a DataFrame.
- Fallbacks: `NIFTYMIDCAP150.NS`, then `NIFTY_MIDCAP_150.NS`.
- Nifty 50 benchmark: `^NSEI`.

`MID150BEES.NS` is an ETF proxy for the Nifty Midcap 150 index, not the index spot series itself; small tracking differences can occur.

## Strategy settings
- Daily timeframe only; latest completed daily candle.
- Level A: breakout above the previous 50 daily candles' high.
- Level A to Level B waiting window: 1–30 daily candles.
- EMA: 20, 50, 200.
- RSI: 14; Level B range 42–55.
- MACD: 8, 17, 9.
- Stochastic %K: 8; Level A requires >70.
- Level A volume: >1.5 × prior 20-session average.
- Level B volume: >=1.2 × prior 20-session average.
- Level B relative strength: 22-session stock return > Nifty 50 return.
- Level B pullback: (low - EMA20) / EMA20 between -0.5% and +2.5%.
- No manual Nifty 500 CSV upload.

## Important
If the app still displays an error mentioning `^NSEMDCP150`, it is running the previous deployment, not this build. Replace `app.py` in the connected GitHub repository and reboot the Streamlit app.
