"""Analysis tools: calculate_risk_metrics, backtest_strategy."""
from __future__ import annotations

from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from . import indicators as I
from . import providers as P

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)


def default_benchmark(symbol: str) -> str:
    return "^NSEI" if symbol.endswith((".NS", ".BO")) else "^GSPC"


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def calculate_risk_metrics(
        ticker: str,
        benchmark: str | None = Field(default=None, description="Index symbol. Defaults to ^NSEI for Indian stocks, ^GSPC otherwise."),
        period: Literal["1y", "2y", "5y"] = "2y",
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """Annualized volatility, beta and correlation vs a benchmark, max drawdown, 1-day historical VaR (95%), Sharpe
        (risk-free rate assumed 0). Computed in code from daily adjusted closes."""
        symbol = P.normalize_ticker(ticker, exchange)
        bench = benchmark or default_benchmark(symbol)
        close = P.fetch_history(symbol, period, "1d")["Close"]
        bclose = P.fetch_history(bench, period, "1d")["Close"]
        # strip tz so indexes align across exchanges
        close.index = close.index.tz_localize(None).normalize()
        bclose.index = bclose.index.tz_localize(None).normalize()
        return P.wrap(I.risk_metrics(close, bclose), symbol=symbol, benchmark=bench, period=period,
                      units_note="Returns/volatility/drawdown/VaR are fractions (0.25 = 25%).")

    @mcp.tool(annotations=READ_ONLY)
    def backtest_strategy(
        ticker: str,
        strategy: Literal["sma_cross", "rsi_reversion"] = "sma_cross",
        params: dict[str, float] | None = Field(
            default=None,
            description="sma_cross: {fast, slow}. rsi_reversion: {period, buy_below, sell_above}. cost_bps (per trade) works for both."),
        period: Literal["2y", "5y", "10y", "max"] = "5y",
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """Backtest a simple long-only strategy on daily data and compare it with buy-and-hold. Signals trade on the
        next bar (no look-ahead). Educational only: past performance does not predict future results."""
        symbol = P.normalize_ticker(ticker, exchange)
        close = P.fetch_history(symbol, period, "1d")["Close"].copy()
        p = dict(params or {})
        allowed = {"sma_cross": {"fast", "slow", "cost_bps"}, "rsi_reversion": {"period", "buy_below", "sell_above", "cost_bps"}}[strategy]
        unknown = set(p) - allowed
        if unknown:
            raise ValueError(f"Unknown params {sorted(unknown)} for {strategy}. Allowed: {sorted(allowed)}")
        if strategy == "sma_cross":
            res = I.backtest_sma_cross(close, int(p.get("fast", 50)), int(p.get("slow", 200)), p.get("cost_bps", 5.0))
        else:
            res = I.backtest_rsi_reversion(close, int(p.get("period", 14)), p.get("buy_below", 30),
                                           p.get("sell_above", 55), p.get("cost_bps", 5.0))
        return P.wrap(res, symbol=symbol, strategy=strategy, params=p or "defaults",
                      disclaimer="Hypothetical results; ignores taxes, slippage beyond cost_bps, and survivorship bias.")
