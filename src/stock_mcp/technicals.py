"""Technical tools: get_technical_indicators, detect_trend."""
from __future__ import annotations

from typing import Annotated, Literal

import pandas as pd
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from . import indicators as I
from . import providers as P

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
IndicatorName = Literal["sma_20", "sma_50", "sma_200", "ema_20", "ema_50", "rsi_14", "macd", "bollinger"]


def _v(x):
    return None if pd.isna(x) else float(x)


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def get_technical_indicators(
        ticker: str,
        indicators: list[IndicatorName] = Field(default=["sma_50", "sma_200", "rsi_14", "macd"], min_length=1),
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """Latest values of common indicators (SMA/EMA, RSI, MACD, Bollinger) with plain-language signals.
        Uses 2 years of daily data so 200-day averages are available."""
        symbol = P.normalize_ticker(ticker, exchange)
        close = P.fetch_history(symbol, "2y", "1d")["Close"].copy()
        close = close.dropna()
        if close.empty:
            raise ValueError(f"No valid closing prices for '{symbol}'.")
        last = float(close.iloc[-1])
        out: dict = {"last_close": last}
        signals: list[str] = []

        for name in dict.fromkeys(indicators):
            if name.startswith(("sma", "ema")):
                kind, n = name.split("_")
                val = _v((I.sma if kind == "sma" else I.ema)(close, int(n)).iloc[-1])
                out[name] = val
                if val:
                    signals.append(f"Price is {'above' if last > val else 'below'} {name.upper()} ({val:.2f})")
            elif name == "rsi_14":
                val = _v(I.rsi(close, 14).iloc[-1])
                out[name] = val
                if val is not None:
                    state = "overbought (>70)" if val > 70 else "oversold (<30)" if val < 30 else "neutral"
                    signals.append(f"RSI(14) = {val:.1f}, {state}")
            elif name == "macd":
                m = I.macd(close).iloc[-1]
                out["macd"] = {k: _v(m[k]) for k in ("macd", "signal", "hist")}
                if pd.notna(m["hist"]):
                    signals.append(f"MACD is {'above' if m['hist'] > 0 else 'below'} its signal line")
            elif name == "bollinger":
                b = I.bollinger(close).iloc[-1]
                out["bollinger"] = {k: _v(b[k]) for k in ("lower", "mid", "upper")}
                if pd.notna(b["upper"]):
                    pos = "above upper band" if last > b["upper"] else "below lower band" if last < b["lower"] else "inside the bands"
                    signals.append(f"Price is {pos}")
        return P.wrap({"values": out, "signals": signals}, symbol=symbol, bars=int(len(close)))

    @mcp.tool(annotations=READ_ONLY)
    def detect_trend(
        ticker: str,
        lookback_days: Annotated[int, Field(ge=20, le=250, description="Window for support/resistance")] = 60,
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """Trend label (uptrend/downtrend/mixed) from price vs 50/200-day averages, plus simple support and
        resistance levels from the recent low/high. A rough heuristic, not a forecast."""
        symbol = P.normalize_ticker(ticker, exchange)
        df = P.fetch_history(symbol, "2y", "1d")
        return P.wrap(I.trend_summary(df, lookback_days), symbol=symbol)
