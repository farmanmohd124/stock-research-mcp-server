"""Market data tools: search_ticker, get_quote, get_price_history."""
from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from . import providers as P

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def search_ticker(query: str = Field(description="Company name or partial symbol, e.g. 'Reliance' or 'infosys'"),
                      max_results: Annotated[int, Field(ge=1, le=10)] = 6) -> dict:
        """Resolve a company name to ticker symbols. Call this FIRST when you are not certain of the exact symbol.
        NSE symbols end in .NS and BSE symbols in .BO (e.g. RELIANCE.NS)."""
        quotes = P.search_symbols(query.strip(), max_results)
        results = [
            {
                "symbol": q.get("symbol"),
                "name": q.get("longname") or q.get("shortname"),
                "exchange": q.get("exchDisp") or q.get("exchange"),
                "type": q.get("quoteType"),
            }
            for q in quotes
            if q.get("quoteType") in ("EQUITY", "ETF", "INDEX", "MUTUALFUND", None)
        ]
        if not results:
            raise ValueError(f"No symbols found for '{query}'. Try a shorter or alternative name.")
        return P.wrap(results)

    @mcp.tool(annotations=READ_ONLY)
    def get_quote(ticker: str = Field(description="Ticker, e.g. 'RELIANCE.NS', 'AAPL', or 'RELIANCE' with exchange"),
                  exchange: Literal["NSE", "BSE"] | None = Field(default=None, description="Set to NSE or BSE if the ticker has no suffix and is Indian")) -> dict:
        """Latest price snapshot: price, day change, volume, day range, 52-week range, market cap."""
        symbol = P.normalize_ticker(ticker, exchange)
        return P.wrap(P.fetch_fast(symbol), symbol=symbol, note="Prices may be delayed ~15 min.")

    @mcp.tool(annotations=READ_ONLY)
    def get_price_history(
        ticker: str,
        period: Literal["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"] = "6mo",
        interval: Literal["1d", "1wk", "1mo"] = "1d",
        max_rows: Annotated[int, Field(ge=5, le=200, description="Max OHLCV rows returned (evenly sampled)")] = 40,
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """OHLCV history, compacted: summary statistics plus an evenly sampled set of rows (adjusted prices)."""
        symbol = P.normalize_ticker(ticker, exchange)
        df = P.fetch_history(symbol, period, interval).copy()
        first, last = float(df["Close"].iloc[0]), float(df["Close"].iloc[-1])
        summary = {
            "rows_available": int(len(df)),
            "start": df.index[0].date().isoformat(),
            "end": df.index[-1].date().isoformat(),
            "first_close": first,
            "last_close": last,
            "change_pct": (last / first - 1) * 100,
            "period_high": float(df["High"].max()),
            "period_low": float(df["Low"].min()),
            "avg_volume": float(df["Volume"].mean()),
        }
        idx = np.unique(np.linspace(0, len(df) - 1, min(max_rows, len(df))).astype(int))
        rows = [
            {"date": df.index[i].date().isoformat(), "open": df["Open"].iloc[i], "high": df["High"].iloc[i],
             "low": df["Low"].iloc[i], "close": df["Close"].iloc[i], "volume": df["Volume"].iloc[i]}
            for i in idx
        ]
        return P.wrap({"summary": summary, "rows": rows}, symbol=symbol, interval=interval, adjusted=True)
