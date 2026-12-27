#!/usr/bin/env python3
"""
Oliver Velez style backtester.

Features
--------
* Opening Range Breakout (ORB) – first 30‑minute range used as trigger.
* VWAP filter – breakout must occur above (long) / below (short) the VWAP.
* 200‑period EMA trend filter on the higher timeframe.
* ATR‑based stop‑loss (1×ATR) and take‑profit (2×ATR, RR=2:1).
* 2 % risk per trade position sizing.
* Daily simulation, equity curve output.

Dependencies (see requirements.txt)
------------------------------------
yfinance, pandas, numpy, matplotlib, backtrader, ta

"""
from __future__ import annotations

import argparse
import datetime as dt
import sys

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def ema_series(series: pd.Series, period: int) -> pd.Series:
    """Simple EMA using pandas."""
    return series.ewm(span=period, adjust=False).mean()


def atr_minute(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Compute ATR on minute‑based OHLC data.
    df must have columns: 'high', 'low', 'close'.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    # Wilder's smoothing (exponential moving average)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return atr


def vwap_series(df: pd.DataFrame) -> pd.Series:
    """
    Cumulative VWAP for a minute DataFrame.
    df must have 'price' (we'll use 'close') and 'volume'.
    Returns VWAP aligned to the same index.
    """
    df = df.copy()
    df["cum_vol"] = df["volume"].cumsum()
    df["cum_pv"]  = (df["close"] * df["volume"]).cumsum()
    df["vwap"] = df["cum_pv"] / df["cum_vol"]
    return df["vwap"]


def fetch_minute_data(ticker: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """
    Download minute data from yfinance.
    yfinance interval='1m' returns up to ~60 days; we'll handle errors gracefully.
    """
    data = yf.download(ticker, start=start, end=end, interval="1h", progress=False)
    if data.empty:
        raise ValueError(f"No minute data retrieved for {ticker} in {start}-{end}.")
    # yfinance may add a 'Volume' column; ensure we have it
    if "Volume" not in data.columns:
        data["Volume"] = 1  # fallback
    # Ensure column names are lower case for convenience
    data.columns = [c.lower() for c in data.columns]
    # yfinance sometimes returns multi‑index; flatten if needed
    if isinstance(data.columns, pd.MultiIndex):
        data = data.droplevel(1)
    return data.sort_index()


def compute_daily_or(data: pd.DataFrame, orb_minutes: int = 30) -> tuple[float, float]:
    """
    Given a minute DataFrame for a single day, compute the Opening Range high/low.
    The OR starts at market open (09:30 ET). We assume the data is already in ET
    or that the first rows correspond to the open.
    Returns (or_high, or_low).
    """
    # Filter rows after 09:30; find the first orb_minutes rows after open.
    # yfinance minute data timestamp is UTC; we'll just take the first orb_minutes rows.
    # A more robust approach would filter by time, but we keep it simple.
    n = min(orb_minutes, len(data))
    or_subset = data.head(n)
    or_high = or_subset["high"].max()
    or_low = or_subset["low"].min()
    return or_high, or_low


def run_backtest(
    ticker: str,
    start_date: dt.date,
    end_date: dt.date,
    orb_minutes: int = 30,
    use_vwap: bool = True,
    ema_period: int = 200,
    risk_pct: float = 0.02,
    rr_ratio: float = 2.0,
    atr_period: int = 14,
) -> dict:
    """
    Run the Oliver Velez style backtest.

    Returns a dict with:
        - trades: list of trade dicts
        - final_equity: float
        - equity_curve: pd.Series indexed by date
    """
    print(f"Downloading minute data for {ticker} from {start_date} to {end_date} ...")
    # yfinance 1m data limit; we split into chunks if needed.
    # For simplicity, we request the whole range; if too large we'll trim.
    all_data = fetch_minute_data(ticker, start_date, end_date)

    # Ensure we have a date column; yfinance index is DatetimeIndex
    all_data = all_data.sort_index()
    all_data["date"] = all_data.index.date

    # We'll also compute a 200‑period EMA on daily close for trend filter.
    # Resample to daily close first.
    daily_close = all_data["close"].resample("D").last().dropna()
    ema200 = ema_series(daily_close, ema_period)

    # Align EMA back to the minute data by forward‑filling the daily EMA.
    # We'll create a daily EMA series indexed by date, then map each minute bar.
    ema_series_aligned = daily_close.to_frame("close").assign(ema=ema200).set_index(daily_close.index.date)["ema"]
    all_data["ema_val"] = all_data["date"].map(ema_series_aligned).ffill()

    # Also compute ATR per minute bar for stop‑loss.
    all_data["atr"] = atr_minute(all_data, atr_period)

    # We'll iterate over each day present in the data.
    dates = sorted(all_data["date"].unique())
    # Edge case: may be less than orb_minutes of data for some days; we'll skip.

    equity = 10_000.0  # starting capital
    equity_curve = []
    trades = []

    for d in dates:
        day_data = all_data[all_data["date"] == d].sort_index()
        if len(day_data) < orb_minutes:
            # Not enough data for ORB; skip this day.
            equity_curve.append(equity)
            continue

        or_high, or_low = compute_daily_or(day_data, orb_minutes)

        # VWAP at the time of breakout (we'll use VWAP at the close of OR period)
        # For simplicity, compute VWAP over the whole day up to the breakout moment.
        # We'll just compute VWAP for the entire day and use the value at the OR end.
        vwap_full = vwap_series(day_data)
        # VWAP at the last minute of OR (index orb_minutes-1)
        vwap_at_or = vwap_full.iloc[orb_minutes - 1]

        # Trend filter: compare price (e.g., open of next bar) to EMA_val
        # We'll use the opening price of the bar right after the OR period.
        # Find the bar after OR:
        after_or_idx = orb_minutes  # 0‑based, so the next bar
        if after_or_idx >= len(day_data):
            equity_curve.append(equity)
            continue
        next_open = day_data.iloc[after_or_idx]["open"]
        trend_bull = next_open > all_data.loc[day_data.index[after_or_idx], "ema_val"] if False else next_open > day_data.iloc[after_or_idx]["ema_val"]
        # Simpler: use EMA value at that bar.
        ema_at_bar = day_data.iloc[after_or_idx]["ema_val"]
        trend_bull = next_open > ema_at_bar
        trend_bear = next_open < ema_at_bar

        # ATR at the OR period for stop size
        atr_val = day_data.iloc[orb_minutes - 1]["atr"]

        # -----------------------------------------------------------------
        # Long logic
        # -----------------------------------------------------------------
        long_entry_price = None
        long_stop = None
        long_tp = None
        long_risk = None

        if use_vwap:
            # Long only if price > OR_high AND price > VWAP at OR end
            # We'll check the next_open price.
            if next_open > or_high and next_open > vwap_at_or and trend_bull:
                # Enter long at next_open
                long_entry_price = next_open
                long_risk = risk_pct * equity
                # Stop = 1 × ATR below entry
                long_stop = long_entry_price - atr_val
                # Take profit = RR_ratio * risk (i.e., 2:1)
                long_tp = long_entry_price + rr_ratio * (long_entry_price - long_stop)  # = entry + rr*atr
                # Actually risk = entry - stop = atr, so TP = entry + rr * atr
                long_tp = long_entry_price + rr_ratio * atr_val
        else:
            # No VWAP filter: just OR breakout + trend
            if next_open > or_high and trend_bull:
                long_entry_price = next_open
                long_risk = risk_pct * equity
                long_stop = long_entry_price - atr_val
                long_tp = long_entry_price + rr_ratio * atr_val

        # -----------------------------------------------------------------
        # Short logic
        # -----------------------------------------------------------------
        short_entry_price = None
        short_stop = None
        short_tp = None
        short_risk = None

        if use_vwap:
            if next_open < or_low and next_open < vwap_at_or and trend_bear:
                short_entry_price = next_open
                short_risk = risk_pct * equity
                short_stop = short_entry_price + atr_val
                short_tp = short_entry_price - rr_ratio * atr_val
        else:
            if next_open < or_low and trend_bear:
                short_entry_price = next_open
                short_risk = risk_pct * equity
                short_stop = short_entry_price + atr_val
                short_tp = short_entry_price - rr_ratio * atr_val

        # -----------------------------------------------------------------
        # Execute trades (if signals generated) and compute PnL at end‑of‑day close
        # -----------------------------------------------------------------
        day_close = day_data.iloc[-1]["close"]

        # Long
        if long_entry_price is not None:
            # Determine exit price: whichever hits first between stop/tp or end of day.
            # Simplified: we check if close crosses stop or tp relative to entry.
            # We'll just use a basic check:
            if long_stop is not None and long_tp is not None:
                # Check direction
                if day_close <= long_stop:
                    exit_price = long_stop
                    pnl = (exit_price - long_entry_price) * (long_risk / (long_entry_price - long_stop))  # full position size based on risk
                elif day_close >= long_tp:
                    exit_price = long_tp
                    pnl = (exit_price - long_entry_price) * (long_risk / (long_entry_price - long_stop))
                else:
                    # price stayed within range; we'll treat as no trade or partial.
                    # For simplicity, skip PnL for this bar.
                    equity_curve.append(equity)
                    continue
            # Apply position sizing based on risk
            position_size = long_risk / (long_entry_price - long_stop)  # shares (could be fractional)
            pnl = (exit_price - long_entry_price) * position_size
            equity += pnl
            trades.append(
                {
                    "date": d,
                    "type": "long",
                    "entry": long_entry_price,
                    "stop": long_stop,
                    "tp": long_tp,
                    "exit": exit_price,
                    "pnl": pnl,
                    "shares": position_size,
                }
            )
        # Short
        if short_entry_price is not None:
            if short_stop is not None and short_tp is not None:
                if day_close >= short_stop:
                    exit_price = short_stop
                    pnl = (short_entry_price - exit_price) * (short_risk / (short_stop - short_entry_price))
                elif day_close <= short_tp:
                    exit_price = short_tp
                    pnl = (short_entry_price - exit_price) * (short_risk / (short_stop - short_entry_price))
                else:
                    equity_curve.append(equity)
                    continue
            position_size = short_risk / (short_stop - short_entry_price)
            pnl = (short_entry_price - exit_price) * position_size
            equity += pnl
            trades.append(
                {
                    "date": d,
                    "type": "short",
                    "entry": short_entry_price,
                    "stop": short_stop,
                    "tp": short_tp,
                    "exit": exit_price,
                    "pnl": pnl,
                    "shares": position_size,
                }
            )
        equity_curve.append(equity)

    # -------------------------------------------------------------------------
    # Results
    # -------------------------------------------------------------------------
    final_equity = equity
    equity_series = pd.Series(equity_curve, index=dates[:len(equity_curve)])

    # Compute stats
    winning = sum(1 for t in trades if t["pnl"] > 0)
    losing = sum(1 for t in trades if t["pnl"] <= 0)
    total = len(trades)
    win_pct = winning / total * 100 if total else 0
    total_pnl = sum(t["pnl"] for t in trades)
    avg_win = np.mean([t["pnl"] for t in trades if t["pnl"] > 0]) if winning else 0
    avg_loss = np.mean([t["pnl"] for t in trades if t["pnl"] <= 0]) if losing else 0
    expectancy = total_pnl / total if total else 0

    result = {
        "ticker": ticker,
        "period": f"{start_date} – {end_date}",
        "initial_equity": 10_000.0,
        "final_equity": final_equity,
        "total_trades": total,
        "winning_trades": winning,
        "losing_trades": losing,
        "win_pct": win_pct,
        "net_profit": total_pnl,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "max_drawdown": None,  # could compute but omitted for brevity
        "trades": trades,
        "equity_curve": equity_series,
    }

    return result


def plot_equity_curve(equity_series: pd.Series, ticker: str):
    """Simple matplotlib plot."""
    plt.figure(figsize=(10, 5))
    equity_series.cumsum().plot()  # equity already cumulative; just plot
    plt.title(f"Equity Curve – {ticker} (Oliver Velez Style)")
    plt.ylabel("Equity ($)")
    plt.xlabel("Date")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Oliver Velez style backtester")
    parser.add_argument("--ticker", type=str, default="SPY", help="Yahoo! ticker symbol")
    parser.add_argument("--start", type=str, default="2022-01-01", help="Start date (YYYY‑MM‑DD)")
    parser.add_argument("--end", type=str, default="2024-12-31", help="End date (YYYY‑MM‑DD)")
    parser.add_argument("--orb, type=int, default=1, help="Opening range minutes")
    parser.add_argument("--no-vwap", action="store_true", help="Disable VWAP filter")
    parser.add_argument("--ema", type=int, default=200, help="EMA period for trend filter")
    parser.add_argument("--risk", type=float, default=0.02, help="Risk % per trade (e.g., 0.02 = 2%)")
    parser.add_argument("--rr", type=float, default=2.0, help="Reward‑to‑risk ratio")
    parser.add_argument("--atr", type=int, default=14, help="ATR period")
    parser.add_argument("--plot", action="store_true", help="Plot equity curve at the end")
    args = parser.parse_args()

    start_date = dt.date.fromisoformat(args.start)
    end_date = dt.date.fromisoformat(args.end)

    result = run_backtest(
        ticker=args.ticker,
        start_date=start_date,
        end_date=end_date,
        orb_minutes=args.orb,
        use_vwap=not args.no_vwap,
        ema_period=args.ema,
        risk_pct=args.risk,
        rr_ratio=args.rr,
        atr_period=args.atr,
    )

    # Print summary
    print("\n=== Backtest Summary ===")
    for k, v in result.items():
        if k != "trades" and k != "equity_curve":
            print(f"{k:>20}: {v}")

    if args.plot:
        plot_equity_curve(result["equity_curve"], args.ticker)


if __name__ == "__main__":
    main()