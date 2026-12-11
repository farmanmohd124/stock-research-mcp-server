"""Fundamentals tools: get_financials, get_key_ratios, compare_stocks, screen_stocks."""
from __future__ import annotations

import asyncio
import operator
from typing import Annotated, Literal

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from . import providers as P

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)

STATEMENTS = {
    ("income", "annual"): "income_stmt",
    ("income", "quarterly"): "quarterly_income_stmt",
    ("balance", "annual"): "balance_sheet",
    ("balance", "quarterly"): "quarterly_balance_sheet",
    ("cashflow", "annual"): "cashflow",
    ("cashflow", "quarterly"): "quarterly_cashflow",
}
OPS = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le, "==": operator.eq}
DEFAULT_COMPARE = ["price", "market_cap", "pe", "pb", "roe", "debt_to_equity", "profit_margin", "revenue_growth"]

# A small default universe for screening (NIFTY large caps). Pass your own `universe` to override.
DEFAULT_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "HINDUNILVR.NS", "ITC.NS",
    "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "SUNPHARMA.NS", "TITAN.NS", "WIPRO.NS", "NESTLEIND.NS", "ULTRACEMCO.NS", "HCLTECH.NS",
]

NOTE_RATIOS = (
    "roe, roa, profit_margin, operating_margin, gross_margin, revenue_growth, earnings_growth, and "
    "dividend_yield are fractions (0.15 = 15%; dividend_yield is normalized so 1.49% = 0.0149). "
    "debt_to_equity is percent-like (50 = 0.5x), may be derived from balance-sheet debt/equity when "
    "Yahoo omits it, and can be unavailable. pe, forward_pe, peg, pb, ps, ev_to_ebitda, and current_ratio "
    "are multiples; beta is unitless; price and market_cap use the provider's reported currency units."
)


class Filter(BaseModel):
    metric: str = Field(description=f"One of: {', '.join(P.RATIO_KEYS)}")
    op: Literal[">", "<", ">=", "<=", "=="]
    value: float


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def get_financials(
        ticker: str,
        statement: Literal["income", "balance", "cashflow"] = "income",
        period: Literal["annual", "quarterly"] = "annual",
        max_periods: Annotated[int, Field(ge=1, le=8)] = 4,
        items: list[str] | None = Field(default=None, description="Optional substrings to keep only matching line items, e.g. ['Total Revenue', 'Net Income']"),
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """Income statement, balance sheet or cash flow, most recent periods first. Use `items` to keep output small."""
        symbol = P.normalize_ticker(ticker, exchange)
        df = P.fetch_statement(symbol, STATEMENTS[(statement, period)]).iloc[:, :max_periods]
        if items:
            wanted = [i.lower() for i in items]
            df = df[[any(w in str(idx).lower() for w in wanted) for idx in df.index]]
            if df.empty:
                raise ValueError("No line items matched. Call again without `items` to see available names.")
        data = {col.date().isoformat(): {str(k): v for k, v in df[col].items()} for col in df.columns}
        return P.wrap(data, symbol=symbol, statement=statement, period=period)

    @mcp.tool(annotations=READ_ONLY)
    def get_key_ratios(ticker: str, exchange: Literal["NSE", "BSE"] | None = None) -> dict:
        """Valuation, profitability, leverage, growth and dividend ratios plus sector/industry."""
        symbol = P.normalize_ticker(ticker, exchange)
        return P.wrap(P.key_ratios(symbol), symbol=symbol, units_note=NOTE_RATIOS)

    @mcp.tool(annotations=READ_ONLY)
    def compare_stocks(
        tickers: list[str] = Field(min_length=2, max_length=6),
        metrics: list[str] | None = Field(default=None, description=f"Subset of: {', '.join(P.RATIO_KEYS)}. Defaults to a core set."),
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """Side-by-side comparison table of key ratios for 2-6 stocks, all from the same data source."""
        metrics = metrics or DEFAULT_COMPARE
        bad = [m for m in metrics if m not in P.RATIO_KEYS]
        if bad:
            raise ValueError(f"Unknown metrics {bad}. Valid: {list(P.RATIO_KEYS)}")
        table, errors = {}, {}
        for t in tickers:
            sym = P.normalize_ticker(t, exchange)
            try:
                r = P.key_ratios(sym)
                table[sym] = {"name": r["name"], **{m: r[m] for m in metrics}}
            except Exception as e:  # keep going so one bad ticker doesn't sink the comparison
                errors[sym] = str(e)
        if not table:
            raise ValueError(f"Could not fetch any of the tickers: {errors}")
        return P.wrap(table, metrics=metrics, errors=errors or None, units_note=NOTE_RATIOS)

    @mcp.tool(annotations=READ_ONLY)
    async def screen_stocks(
        filters: list[Filter] = Field(min_length=1, max_length=6),
        universe: list[str] | None = Field(default=None, description="Tickers to screen. Defaults to ~20 NIFTY large caps."),
        limit: Annotated[int, Field(ge=1, le=30)] = 10,
        ctx: Context = None,
    ) -> dict:
        """Filter a list of stocks by ratio conditions, e.g. pe < 25 AND roe > 0.15. Reports progress while scanning.
        Stocks missing a filtered metric are excluded and counted in `skipped`."""
        for f in filters:
            if f.metric not in P.RATIO_KEYS:
                raise ValueError(f"Unknown metric '{f.metric}'. Valid: {list(P.RATIO_KEYS)}")
        syms = [P.normalize_ticker(u) for u in (universe or DEFAULT_UNIVERSE)]
        matches, skipped, failed = [], [], {}
        for i, sym in enumerate(syms):
            if ctx:
                await ctx.report_progress(i, len(syms), f"Checking {sym}")
            try:
                r = await asyncio.to_thread(P.key_ratios, sym)
            except Exception as e:
                failed[sym] = str(e)
                continue
            vals = [r.get(f.metric) for f in filters]
            if any(v is None for v in vals):
                skipped.append(sym)
                continue
            if all(OPS[f.op](v, f.value) for f, v in zip(filters, vals)):
                matches.append({"symbol": sym, "name": r["name"], **{f.metric: r[f.metric] for f in filters}})
        if ctx:
            await ctx.report_progress(len(syms), len(syms), "Done")
        return P.wrap(matches[:limit], screened=len(syms), matched=len(matches),
                      skipped=skipped, failed=failed or None, units_note=NOTE_RATIOS)
