"""
fetch_xm_gold_m1.py
-------------------
Fetch 1‑minute GOLD (XAUUSD) candles from MetaTrader 5 (tested with XM Global),
save to CSV, and print a small preview.

Prereqs (Windows):
1) Install XM MT5 terminal and log into your Real/Demo account in the terminal.
2) In MT5: make sure the GOLD/XAUUSD symbol is visible in Market Watch (right‑click > Symbols > search "gold"/"xau").
3) Python: create a venv and install packages:
   py -m venv .venv
   .venv\Scripts\activate
   pip install MetaTrader5 pandas pytz

How to run:
   python fetch_xm_gold_m1.py --bars 10000                # last 10,000 1‑min bars
   python fetch_xm_gold_m1.py --days 5                    # last 5 days
   python fetch_xm_gold_m1.py --from 2025-08-20 --to 2025-08-28
   python fetch_xm_gold_m1.py --symbol GOLDmicro          # if your account uses micro symbols
   python fetch_xm_gold_m1.py --path "C:\\Program Files\\XM MT5\\terminal64.exe"  # if needed
"""

from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import sys
import os

import pandas as pd
import pytz
import MetaTrader5 as mt5


# ------------ Settings you can customize -----------------
# If your MT5 terminal is NOT the default location, set TERMINAL_PATH.
# Otherwise leave as None and we'll try the default.
TERMINAL_PATH: str | None = None  # e.g., r"C:\Program Files\MetaTrader 5\terminal64.exe"

# If you are already logged in inside the MT5 terminal, you can leave these as None.
LOGIN: int | None = None
PASSWORD: str | None = None
SERVER: str | None = None        # e.g., "XMGlobal-MT5 6" (copy exact name from MT5)
# ---------------------------------------------------------


def init_mt5(path: str | None, login: int | None, password: str | None, server: str | None) -> None:
    """Initialize connection to MT5; raise on failure."""
    ok = False
    if path:
        if login is None:
            ok = mt5.initialize(path=path)
        else:
            ok = mt5.initialize(path=path, login=login, password=password, server=server)
    else:
        if login is None:
            ok = mt5.initialize()
        else:
            ok = mt5.initialize(login=login, password=password, server=server)

    if not ok:
        code, msg = mt5.last_error()
        raise RuntimeError(f"MT5 initialize() failed [{code}]: {msg}")

    v = mt5.version()
    print(f"✔ MT5 initialized. Version: {v}")
    ti = mt5.terminal_info()
    if ti:
       print(f"Terminal path: {ti.path}\nData path: {ti.data_path}\nConnected: {ti.connected}")


def find_gold_symbols() -> list[str]:
    """Return broker symbols that look like GOLD/XAUUSD for your account."""
    symbols = mt5.symbols_get()
    names = set()
    for s in symbols:
        n = s.name.upper()
        if ("XAU" in n and "USD" in n) or ("GOLD" in n):
            names.add(s.name)
    return sorted(names)


def ensure_symbol(symbol: str) -> None:
    """Make sure the symbol exists and is visible in Market Watch."""
    info = mt5.symbol_info(symbol)
    if info is None:
        raise ValueError(f"Symbol '{symbol}' not found in your broker. "
                         "Open MT5 > Market Watch > Symbols and enable it.")
    if not info.visible:
        if not mt5.symbol_select(symbol, True):
            code, msg = mt5.last_error()
            raise RuntimeError(f"Failed to select '{symbol}' [{code}]: {msg}")


def fetch_m1_range(symbol: str,
                   start_utc: datetime,
                   end_utc: datetime) -> pd.DataFrame:
    """Fetch 1‑minute bars for [start, end) in UTC and return a DataFrame."""
    ensure_symbol(symbol)
    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, start_utc, end_utc)
    if rates is None:
        code, msg = mt5.last_error()
        raise RuntimeError(f"copy_rates_range() returned None [{code}]: {msg}")

    df = pd.DataFrame(rates)
    if df.empty:
        raise RuntimeError("No data returned (empty DataFrame). Try a different date range or symbol.")

    # Convert epoch seconds to timezone-aware datetimes
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.rename(columns={
        "time": "datetime_utc",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "tick_volume": "TickVol",
        "real_volume": "Volume",
    }, inplace=True)
    # Reorder columns if present
    cols = [c for c in ["datetime_utc", "Open", "High", "Low", "Close", "TickVol", "Volume", "spread"] if c in df.columns]
    df = df[cols]
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch 1‑minute GOLD (XAUUSD) candles from MT5 (XM Global).")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--bars", type=int, help="Fetch last N 1‑minute bars (ignores --from/--to/--days).")
    g.add_argument("--days", type=int, help="Fetch last N days up to now (UTC).")

    parser.add_argument("--from", dest="date_from", type=str, help="Start date (YYYY-MM-DD) in your local time (Asia/Dubai by default).")
    parser.add_argument("--to", dest="date_to", type=str, help="End date (YYYY-MM-DD, inclusive) in your local time (Asia/Dubai by default).")
    parser.add_argument("--symbol", type=str, default=None, help="Broker symbol to use (e.g., GOLD, XAUUSD, GOLDmicro).")
    parser.add_argument("--path", type=str, default=None, help="Full path to terminal64.exe if MT5 isn't at the default location.")
    parser.add_argument("--tz", type=str, default="Asia/Dubai", help="Your local timezone for CLI date inputs and CSV (default: Asia/Dubai).")
    parser.add_argument("--out", type=str, default="gold_m1.csv", help="CSV filename to write (default: gold_m1.csv)")

    args = parser.parse_args()

    # Initialize MT5
    path = args.path or TERMINAL_PATH
    try:
        init_mt5(path, LOGIN, PASSWORD, SERVER)
    except Exception as e:
        sys.exit(str(e))

    # Pick a symbol
    symbol = args.symbol
    if not symbol:
        candidates = find_gold_symbols()
        if not candidates:
            mt5.shutdown()
            sys.exit("Could not auto-detect a GOLD/XAUUSD symbol. Please specify --symbol explicitly.")
        print("Gold-like symbols detected:", candidates)
        symbol = candidates[0]
        print(f"Using symbol: {symbol}")

    # Build the time window
    # MT5 expects UTC datetimes for copy_rates_*
    tz_local = pytz.timezone(args.tz)

    if args.bars is not None:
        # Use copy_rates_from_pos for "last N bars"
        ensure_symbol(symbol)
        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, max(1, args.bars))
        if rates is None:
            code, msg = mt5.last_error()
            mt5.shutdown()
            sys.exit(f"copy_rates_from_pos() failed [{code}]: {msg}")
        df = pd.DataFrame(rates)
        if df.empty:
            mt5.shutdown()
            sys.exit("No data returned (empty DataFrame) for --bars.")
        df["datetime_utc"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.drop(columns=["time"], inplace=True)
        df.rename(columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "tick_volume": "TickVol",
            "real_volume": "Volume",
        }, inplace=True)
        cols = [c for c in ["datetime_utc", "Open", "High", "Low", "Close", "TickVol", "Volume", "spread"] if c in df.columns]
        df = df[cols]
    else:
        now_utc = datetime.now(timezone.utc)

        if args.days is not None:
            start_utc = now_utc - timedelta(days=max(1, args.days))
            end_utc = now_utc
        else:
            if not args.date_from or not args.date_to:
                # Default: last 5 days
                start_utc = now_utc - timedelta(days=5)
                end_utc = now_utc
            else:
                # Parse CLI dates in local tz, convert to UTC
                try:
                    start_local = tz_local.localize(datetime.strptime(args.date_from, "%Y-%m-%d"))
                    # include the full end day till 23:59:59
                    end_local = tz_local.localize(datetime.strptime(args.date_to, "%Y-%m-%d")) + timedelta(days=1)
                except ValueError:
                    mt5.shutdown()
                    sys.exit("Dates must be in YYYY-MM-DD format.")
                start_utc = start_local.astimezone(timezone.utc)
                end_utc = end_local.astimezone(timezone.utc)

        df = fetch_m1_range(symbol, start_utc, end_utc)

    # Also provide a local-time column for convenience
    df["datetime_local"] = df["datetime_utc"].dt.tz_convert(tz_local)
    # Put local time first
    new_cols = ["datetime_local"] + [c for c in df.columns if c != "datetime_local"]
    df = df[new_cols]
    df.set_index("datetime_local", inplace=True)
    df.sort_index(inplace=True)

    # Save & preview
    df.to_csv(args.out, index=True)
    print(f"✔ Saved {len(df):,} rows to {args.out}")
    print(df.tail(10))

    mt5.shutdown()


if __name__ == "__main__":
    main()
