
import yfinance as yf
import pandas as pd
import numpy as np
from tradingview_ta import TA_Handler, Interval
from typing import Dict, Any
import concurrent.futures
import time
import threading
from functools import wraps

# ---------- CACHING ----------

def ttl_cache(ttl_seconds: int = 5):
    """A simple time-to-live (TTL) cache decorator."""
    cache = {}
    lock = threading.Lock()

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create a cache key from function name, args, and kwargs
            key = (func.__name__, args, frozenset(kwargs.items()))

            with lock:
                if key in cache:
                    result, timestamp = cache[key]
                    if time.time() - timestamp < ttl_seconds:
                        return result

            result = func(*args, **kwargs)

            with lock:
                cache[key] = (result, time.time())

            return result
        return wrapper
    return decorator

@ttl_cache(ttl_seconds=5)
def get_yf_history(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Cached function to fetch historical data from yfinance."""
    return yf.Ticker(symbol).history(period=period, interval=interval)

@ttl_cache(ttl_seconds=5)
def get_yf_info(symbol: str) -> dict:
    """Cached function to fetch stock info from yfinance."""
    return yf.Ticker(symbol).info

@ttl_cache(ttl_seconds=5)
def get_tv_analysis(symbol: str, exchange: str, screener: str, interval: Any):
    """Cached function to fetch analysis from TradingView."""
    handler = TA_Handler(
        symbol=symbol,
        exchange=exchange,
        screener=screener,
        interval=interval,
        timeout=10
    )
    return handler.get_analysis()

# ---------- NORMALIZATION ----------

def normalize_strength(value: float, threshold: float) -> float:
    if threshold == 0:
        return 0.0
    return min(max(value / threshold, -1.0), 1.0)

# ---------- EXECUTOR ----------

def threaded_executor(func, items, max_workers=3, use_processes=False, *args, **kwargs):
    executor_cls = (
        concurrent.futures.ProcessPoolExecutor
        if use_processes else
        concurrent.futures.ThreadPoolExecutor
    )

    results = []
    with executor_cls(max_workers=max_workers) as executor:
        futures = [
            executor.submit(func, item, *args, **kwargs)
            for item in items
        ]
        for f in concurrent.futures.as_completed(futures):
            try:
                results.append(f.result())
            except Exception as e:
                results.append({"error": str(e)})
    return results

# ---------- INDICATORS ----------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()

def adx(df: pd.DataFrame, period: int = 14):
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = atr(df, period)

    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / tr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / tr

    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx_val = dx.ewm(alpha=1 / period, adjust=False).mean()

    return adx_val, plus_di, minus_di

def ema_slope(series: pd.Series, period: int = 50, lookback: int = 5) -> float:
    if len(series) < period + lookback:
        return 0.0
    e = ema(series, period)
    return (e.iloc[-1] - e.iloc[-lookback]) / e.iloc[-lookback]

# ---------- SNAPSHOT ----------

def stock_snapshot(info):
    return {
        "name": info.get("longName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "current_price": info.get("currentPrice"),
        "previous_close": info.get("previousClose"),
        "day_range": {
            "low": info.get("dayLow"),
            "high": info.get("dayHigh"),
        },
        "52_week_range": {
            "low": info.get("fiftyTwoWeekLow"),
            "high": info.get("fiftyTwoWeekHigh"),
        },
        "market_cap": info.get("marketCap"),
        "beta": info.get("beta"),
        "volume": info.get("volume"),
        "avg_volume_3m": info.get("averageDailyVolume3Month"),
    }
def stock_fandamentals(info):
    return {
        "valuation": {
            "forward_pe": info.get("forwardPE"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
        },
        "quality": {
            "roe": info.get("returnOnEquity"),
            "operating_margin": info.get("operatingMargins"),
        },
        "growth": {
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
        },
        "financial_risk": {
            "debt_to_equity": info.get("debtToEquity"),
            "free_cash_flow": info.get("freeCashflow"),
        },
        "shareholder_return": {
            "dividend_yield": info.get("dividendYield"),
            "institutional_holding_pct": info.get("heldPercentInstitutions"),
        }
    }
def stock_techenicals(tv):
    return {
        "momentum": {
            "rsi": tv.get("RSI"),
            "stochastic_k": tv.get("Stoch.K"),
            "stochastic_d": tv.get("Stoch.D"),
        },
        "trend_strength": {
            "adx": tv.get("ADX"),
            "plus_di": tv.get("ADX+DI"),
            "minus_di": tv.get("ADX-DI"),
        },
        "trend_direction": {
            "price": tv.get("close"),
            "ema_20": tv.get("EMA20"),
            "ema_50": tv.get("EMA50"),
            "ema_200": tv.get("EMA200"),
        },
        "momentum_shift": {
            "macd": tv.get("MACD.macd"),
            "signal": tv.get("MACD.signal"),
        },
        "volatility": {
            "bollinger_lower": tv.get("BB.lower"),
            "bollinger_upper": tv.get("BB.upper"),
        },
        "key_levels": {
            "support": tv.get("Pivot.M.Fibonacci.S1"),
            "pivot": tv.get("Pivot.M.Fibonacci.Middle"),
            "resistance": tv.get("Pivot.M.Fibonacci.R1"),
        },
    }
# ---------- MAIN ----------

TV_INTERVAL_MAP = {
    "1d": Interval.INTERVAL_1_DAY,
    "1h": Interval.INTERVAL_1_HOUR,
    "15m": Interval.INTERVAL_15_MINUTES,
    "5m": Interval.INTERVAL_5_MINUTES,
}

def get_stock_trend(
    symbol: str,
    index_features: dict,
    interval: str,
    period: str,
    detailed: bool = False
) -> Dict[str, Any]:
    try:
        clean = symbol.replace(".NS", "").upper()
        yf_symbol = f"{clean}.NS"

        ticker = yf.Ticker(yf_symbol)
        stock = ticker.history(period=period, interval=interval).dropna().tail(300)

        if stock.empty:
            return {"symbol": clean, "error": "No OHLC data"}

        close, idx_close = stock["Close"].align(index_features["close"], join="inner")

        price = close.iloc[-1]

        ema20 = ema(close, 20).iloc[-1]
        ema50 = ema(close, 50).iloc[-1]
        ema200 = ema(close, 200).iloc[-1] if len(close) >= 200 else None
        ema50_slope = ema_slope(close, 50)

        rsi_val = rsi(close).iloc[-1]
        adx_val, plus_di, minus_di = adx(stock.loc[close.index])
        adx_val = adx_val.iloc[-1]

        rs_series = close / idx_close
        rs_slope = ema_slope(rs_series, 20)

        index_trend_ok = idx_close.iloc[-1] > index_features["ema50"]

        analysis = get_tv_analysis(
            symbol=clean,
            exchange="NSE",
            screener="india",
            interval=TV_INTERVAL_MAP[interval]
        )
        summary = analysis.summary if analysis is not None else None
        buy = sell = neutral = 0.0

        if ema200 and price > ema20 > ema50 > ema200:
            buy += 3.0 * abs(normalize_strength((ema20 - ema50) / ema50, 0.03))
        elif ema200 and price < ema20 < ema50 < ema200:
            sell += 3.0 * abs(normalize_strength((ema50 - ema20) / ema50, 0.03))
        else:
            neutral += 2.0

        slope = normalize_strength(ema50_slope, 0.02)
        buy += max(slope, 0) * 2.0
        sell += abs(min(slope, 0)) * 2.0

        if adx_val >= 20:
            strength = normalize_strength(adx_val - 20, 30)
            if plus_di.iloc[-1] > minus_di.iloc[-1]:
                buy += 2.0 * strength
            else:
                sell += 2.0 * strength
        else:
            neutral += 1.5

        rsi_strength = normalize_strength(rsi_val - 50, 20)
        buy += max(rsi_strength, 0) * 1.5
        sell += abs(min(rsi_strength, 0)) * 1.5

        rs_strength = normalize_strength(rs_slope, 0.01)
        buy += max(rs_strength, 0) * 2.0
        sell += abs(min(rs_strength, 0)) * 2.0

        if not index_trend_ok:
            neutral += 2.0

        if summary is not None:
            buy += summary.get("BUY", 0)
            sell += summary.get("SELL", 0)
            neutral += summary.get("NEUTRAL", 0)

        total = buy + sell + neutral
        rec = max(("BULLISH", buy), ("BEARISH", sell), ("NEUTRAL", neutral), key=lambda x: x[1])[0]

        score = int(((max(buy, sell, neutral) / total) * 65) + (min(adx_val, 50) / 50 * 35))

        payload = {
            "symbol": clean,
            "trend_analysis": {
                "TREND": rec,
                "STRENGTH": int(score),
                "BULLISH": round(float(buy), 2),
                "BEARISH": round(float(sell), 2),
                "NEUTRAL": round(float(neutral), 2),
            }
        }


        if detailed:
            tv_indicators = analysis.indicators if analysis else None
            info = get_yf_info(yf_symbol)
            snapshot = stock_snapshot(info) if info and info is not None and len(info) > 5 else None
            if snapshot:
                payload["overview"] = snapshot

            if info:
                payload["fundamentals"] = stock_fandamentals(info)

            if tv_indicators:
                payload["technicals"] = stock_techenicals(tv_indicators)

        return payload

    except Exception as e:
        return {"symbol": symbol, "error": str(e)}