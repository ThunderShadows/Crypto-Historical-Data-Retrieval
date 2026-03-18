"""
crypto_data.py
==============
Crypto Historical Data Retrieval - Core Module

API Used: Binance Public REST API
  - Endpoint : https://api.binance.com/api/v3/klines
  - No API key required for public endpoints
  - Supports 1000+ trading pairs (BTCUSDT, ETHUSDT, BNBUSDT, …)
  - Available timeframes: 1m, 5m, 15m, 1h, 4h, 1d, 1w, 1M
  - Data availability: from each asset's listing date up to present

Functions:
  fetch_crypto_data(crypto_pair, start_date) → DataFrame
  calculate_metrics(data, variable1, variable2) → DataFrame
"""

import time
import requests
import numpy as np
import pandas as pd
from datetime import datetime


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
REQUEST_DELAY = 0.2  # seconds between paginated requests (courtesy rate limit)


# ---------------------------------------------------------------------------
# Step 2 – Data Retrieval
# ---------------------------------------------------------------------------

def fetch_crypto_data(crypto_pair: str, start_date: str) -> pd.DataFrame:
    """
    Fetch daily historical OHLC data for a cryptocurrency pair from Binance.

    Parameters
    ----------
    crypto_pair : str
        Trading pair in "BASE/QUOTE" format, e.g. "BTC/USDT" or "BTC/USD".
        "USD" is automatically mapped to "USDT" for Binance compatibility.
    start_date : str
        Earliest date to retrieve data for, in "YYYY-MM-DD" format.

    Returns
    -------
    pd.DataFrame
        Columns: Date, Open, High, Low, Close
        Rows are sorted chronologically from start_date to today.

    Raises
    ------
    requests.HTTPError
        If the Binance API returns an HTTP error status.
    ValueError
        If the pair cannot be resolved or no data is returned.
    """
    # --- Normalise the trading pair symbol ---------------------------------
    # "BTC/USDT" → "BTCUSDT";  "BTC/USD" → "BTCUSDT"
    symbol = crypto_pair.replace("/", "").upper()
    if symbol.endswith("USD") and not symbol.endswith("USDT"):
        symbol += "T"

    # --- Convert start_date to millisecond epoch ---------------------------
    start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp() * 1000)
    end_ts = int(datetime.now().timestamp() * 1000)

    all_candles = []
    current_start = start_ts

    # --- Paginate through results (Binance max 1 000 candles per request) --
    while current_start < end_ts:
        params = {
            "symbol": symbol,
            "interval": "1d",
            "startTime": current_start,
            "endTime": end_ts,
            "limit": 1000,
        }

        response = requests.get(BINANCE_KLINES_URL, params=params, timeout=15)
        response.raise_for_status()
        candles = response.json()

        if not candles:
            break  # no more data

        all_candles.extend(candles)

        if len(candles) < 1000:
            break  # last page

        # Advance start to the millisecond after the last returned candle
        current_start = candles[-1][0] + 86_400_000  # +1 day in ms
        time.sleep(REQUEST_DELAY)

    if not all_candles:
        raise ValueError(f"No data returned for {symbol} from {start_date}.")

    # --- Build DataFrame ---------------------------------------------------
    # Binance kline columns: open_time, open, high, low, close, volume, …
    df = pd.DataFrame(all_candles, columns=[
        "open_time", "Open", "High", "Low", "Close",
        "volume", "close_time", "quote_vol",
        "num_trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ])

    df["Date"] = pd.to_datetime(df["open_time"], unit="ms").dt.date
    df = df[["Date", "Open", "High", "Low", "Close"]].copy()

    # Cast price columns to float
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = df[col].astype(float)

    df = df.sort_values("Date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Step 3 – Metric Calculations
# ---------------------------------------------------------------------------

def calculate_metrics(data: pd.DataFrame, variable1: int, variable2: int) -> pd.DataFrame:
    """
    Add historical and forward-looking price metrics to the OHLC DataFrame.

    Parameters
    ----------
    data : pd.DataFrame
        Output of fetch_crypto_data – must contain Date, Open, High, Low, Close.
    variable1 : int
        Look-back window in trading days for historical high/low metrics.
        E.g. 7 → metrics are computed over the past 7 days including today.
    variable2 : int
        Look-forward window in trading days for future high/low metrics.
        E.g. 5 → metrics are computed over the next 5 days (excluding today).

    Returns
    -------
    pd.DataFrame
        Original columns plus 10 derived metric columns:
          High_Last_{v1}_Days, Days_Since_High_Last_{v1}_Days,
          %_Diff_From_High_Last_{v1}_Days,
          Low_Last_{v1}_Days,  Days_Since_Low_Last_{v1}_Days,
          %_Diff_From_Low_Last_{v1}_Days,
          High_Next_{v2}_Days, %_Diff_From_High_Next_{v2}_Days,
          Low_Next_{v2}_Days,  %_Diff_From_Low_Next_{v2}_Days
    """
    df = data.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    v1, v2 = variable1, variable2
    n = len(df)

    # --- Historical metrics (look-back = v1 days, inclusive of today) ------

    high_last = np.empty(n)
    low_last = np.empty(n)
    days_since_high = np.empty(n, dtype=int)
    days_since_low = np.empty(n, dtype=int)

    for i in range(n):
        start_idx = max(0, i - v1 + 1)         # window: [start_idx .. i]
        window_high = df["High"].iloc[start_idx: i + 1]
        window_low = df["Low"].iloc[start_idx: i + 1]

        # Highest / lowest price in the window
        high_last[i] = window_high.max()
        low_last[i] = window_low.min()

        # Index of the occurrence of that high/low (last occurrence if ties)
        high_idx = window_high.values[::-1].argmax()   # positions from right
        low_idx = window_low.values[::-1].argmin()

        # Convert to calendar-day difference
        high_date = df["Date"].iloc[i - high_idx]
        low_date = df["Date"].iloc[i - low_idx]
        days_since_high[i] = (df["Date"].iloc[i] - high_date).days
        days_since_low[i] = (df["Date"].iloc[i] - low_date).days

    df[f"High_Last_{v1}_Days"] = high_last
    df[f"Days_Since_High_Last_{v1}_Days"] = days_since_high
    df[f"%_Diff_From_High_Last_{v1}_Days"] = (
        (df["Close"] - df[f"High_Last_{v1}_Days"]) / df[f"High_Last_{v1}_Days"] * 100
    ).round(4)

    df[f"Low_Last_{v1}_Days"] = low_last
    df[f"Days_Since_Low_Last_{v1}_Days"] = days_since_low
    df[f"%_Diff_From_Low_Last_{v1}_Days"] = (
        (df["Close"] - df[f"Low_Last_{v1}_Days"]) / df[f"Low_Last_{v1}_Days"] * 100
    ).round(4)

    # --- Future metrics (look-forward = v2 days, exclusive of today) -------
    # High_Next_{v2}_Days[i] = max(High[i+1 .. i+v2])
    # Low_Next_{v2}_Days[i]  = min(Low[i+1  .. i+v2])

    future_high = np.full(n, np.nan)
    future_low = np.full(n, np.nan)

    for i in range(n - 1):          # last row has no future → stays NaN
        end_idx = min(i + v2 + 1, n)
        future_high[i] = df["High"].iloc[i + 1: end_idx].max()
        future_low[i] = df["Low"].iloc[i + 1: end_idx].min()

    df[f"High_Next_{v2}_Days"] = future_high
    df[f"%_Diff_From_High_Next_{v2}_Days"] = (
        (df[f"High_Next_{v2}_Days"] - df["Close"]) / df["Close"] * 100
    ).round(4)

    df[f"Low_Next_{v2}_Days"] = future_low
    df[f"%_Diff_From_Low_Next_{v2}_Days"] = (
        (df[f"Low_Next_{v2}_Days"] - df["Close"]) / df["Close"] * 100
    ).round(4)

    return df
