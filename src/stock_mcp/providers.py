"""Data access layer: yfinance wrappers with caching, throttling and uniform output envelopes."""
from __future__ import annotations

import logging
import math
import threading
import time
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger("stock_mcp")

# ---------------------------------------------------------------- helpers

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def wrap(data: Any, source: str = "yfinance (Yahoo Finance, unofficial)", **extra: Any) -> dict:
    """Every tool returns this shape so the model can always cite source + timestamp."""
    return {"data": clean(data), "source": source, "as_of": now_iso(), **extra}


def clean(o: Any) -> Any:
    """Make pandas/numpy objects JSON-safe (NaN/inf -> None, Timestamps -> ISO strings)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (pd.Timestamp, datetime, date)):
        return o.isoformat()
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    return o


def normalize_ticker(ticker: str, exchange: str | None = None) -> str:
    t = (ticker or "").strip().upper()
    if not t:
        raise ValueError("ticker is empty.")
    if "." in t or t.startswith("^") or "=" in t:
        return t  # already has a suffix / is an index / FX
    suffix = {"NSE": ".NS", "NS": ".NS", "BSE": ".BO", "BO": ".BO"}.get((exchange or "").upper())
    return t + suffix if suffix else t


# ---------------------------------------------------------------- cache + throttle

_cache: dict[tuple, tuple[float, Any]] = {}
_cache_lock = threading.Lock()
_last_call = 0.0
_throttle_lock = threading.Lock()
MIN_INTERVAL = 0.25  # seconds between upstream calls


def cached(ttl: float):
    """Cache by positional args (must be hashable)."""
    def deco(fn):
        def wrapper(*args):
            key = (fn.__name__, args)
            now = time.monotonic()
            with _cache_lock:
                hit = _cache.get(key)
                if hit and now - hit[0] < ttl:
                    if fn.__name__ in ("fetch_fast", "_search_symbols_cached"):
                        log.info("Provider cache hit: %s", fn.__name__)
                    return hit[1]
            _throttle()
            val = fn(*args)
            with _cache_lock:
                _cache[key] = (time.monotonic(), val)
            return val
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


def _throttle() -> None:
    global _last_call
    with _throttle_lock:
        wait = MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


# ---------------------------------------------------------------- fetchers

@cached(60)
def fetch_fast(symbol: str) -> dict:
    fi = yf.Ticker(symbol).fast_info
    def g(*names):
        for n in names:
            try:
                v = fi[n]
                if v is not None:
                    return v
            except Exception:
                continue
        return None
    out = {
        "symbol": symbol,
        "last_price": g("last_price", "lastPrice"),
        "previous_close": g("previous_close", "previousClose"),
        "open": g("open"),
        "day_high": g("day_high", "dayHigh"),
        "day_low": g("day_low", "dayLow"),
        "volume": g("last_volume", "lastVolume"),
        "fifty_two_week_high": g("year_high", "yearHigh"),
        "fifty_two_week_low": g("year_low", "yearLow"),
        "market_cap": g("market_cap", "marketCap"),
        "currency": g("currency"),
        "exchange": g("exchange"),
    }
    if out["last_price"] is None:
        raise ValueError(f"No quote found for '{symbol}'." + did_you_mean(symbol))
    lp, pc = out["last_price"], out["previous_close"]
    if lp is not None and pc:
        out["change"] = lp - pc
        out["change_pct"] = (lp / pc - 1) * 100
    return out


@cached(900)
def fetch_info(symbol: str) -> dict:
    info = yf.Ticker(symbol).info
    if not info or len(info) < 5:
        raise ValueError(f"No company data found for '{symbol}'." + did_you_mean(symbol))
    return info


@cached(900)
def fetch_history(symbol: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No price history for '{symbol}' ({period}/{interval})." + did_you_mean(symbol))
    return df


@cached(3600)
def fetch_statement(symbol: str, attr: str) -> pd.DataFrame:
    df = getattr(yf.Ticker(symbol), attr)
    if df is None or df.empty:
        raise ValueError(f"No {attr} data for '{symbol}'.")
    return df


@cached(600)
def fetch_news(symbol: str) -> list:
    ticker = yf.Ticker(symbol)
    get_news = getattr(ticker, "get_news", None)
    if get_news is not None:
        return get_news(count=25) or []
    return ticker.news or []


@cached(300)
def _search_symbols_cached(query: str, n: int) -> list[dict]:
    res = yf.Search(query, max_results=n)
    return list(res.quotes or [])


def search_symbols(query: str, n: int) -> list[dict]:
    normalized_query = " ".join(query.split()).casefold()
    return _search_symbols_cached(normalized_query, n)


def did_you_mean(symbol: str) -> str:
    """Best-effort hint appended to 'not found' errors so the model can recover."""
    try:
        quotes = search_symbols(symbol.split(".")[0], 3)
        if quotes:
            opts = ", ".join(f"{q.get('symbol')} ({q.get('shortname') or q.get('longname')})" for q in quotes)
            return f" Did you mean: {opts}? Use search_ticker to confirm."
    except Exception:
        pass
    return " Use search_ticker to find the correct symbol (NSE tickers end in .NS, BSE in .BO)."


# ---------------------------------------------------------------- ratios

RATIO_KEYS = {
    "price": "currentPrice",
    "market_cap": "marketCap",
    "pe": "trailingPE",
    "forward_pe": "forwardPE",
    "peg": "pegRatio",
    "pb": "priceToBook",
    "ps": "priceToSalesTrailing12Months",
    "ev_to_ebitda": "enterpriseToEbitda",
    "roe": "returnOnEquity",
    "roa": "returnOnAssets",
    "debt_to_equity": "debtToEquity",
    "current_ratio": "currentRatio",
    "profit_margin": "profitMargins",
    "operating_margin": "operatingMargins",
    "gross_margin": "grossMargins",
    "revenue_growth": "revenueGrowth",
    "earnings_growth": "earningsGrowth",
    "dividend_yield": "dividendYield",
    "beta": "beta",
}


def key_ratios(symbol: str) -> dict:
    info = fetch_info(symbol)
    out = {k: info.get(v) for k, v in RATIO_KEYS.items()}
    dividend_yield = out["dividend_yield"]
    if dividend_yield is not None:
        dividend_yield = float(dividend_yield)
        if math.isfinite(dividend_yield) and dividend_yield > 1:
            dividend_yield /= 100
        out["dividend_yield"] = dividend_yield
    if out["debt_to_equity"] is None or pd.isna(out["debt_to_equity"]):
        try:
            balance_sheet = fetch_statement(symbol, "balance_sheet")
            debt_row = "Total Debt" if "Total Debt" in balance_sheet.index else None
            equity_row = next(
                (name for name in (
                    "Stockholders Equity",
                    "Common Stock Equity",
                    "Total Stockholder Equity",
                    "Total Equity Gross Minority Interest",
                ) if name in balance_sheet.index),
                None,
            )
            if debt_row and equity_row:
                for column in balance_sheet.columns:
                    debt = balance_sheet.at[debt_row, column]
                    equity = balance_sheet.at[equity_row, column]
                    if pd.notna(debt) and pd.notna(equity) and float(equity) != 0:
                        ratio = float(debt) / float(equity) * 100
                        if math.isfinite(ratio):
                            out["debt_to_equity"] = ratio
                            break
        except Exception as exc:
            log.warning("Could not derive debt_to_equity for %s from its balance sheet: %s", symbol, exc)
    out.update({
        "name": info.get("longName") or info.get("shortName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "currency": info.get("currency") or info.get("financialCurrency"),
    })
    return out
