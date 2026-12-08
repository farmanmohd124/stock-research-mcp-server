"""Reusable prompt templates (user-triggered workflows)."""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP


def register(mcp: FastMCP) -> None:
    @mcp.prompt(title="Due diligence")
    def due_diligence(ticker: str) -> str:
        """Full due-diligence workflow for one stock."""
        return f"""Run a due-diligence review of {ticker} using the stock-research tools.
1. search_ticker if the symbol is uncertain, then get_quote.
2. get_key_ratios and get_financials (income + cash flow, last 4 annual periods): comment on growth, margins, leverage, cash conversion.
3. calculate_risk_metrics and detect_trend.
4. get_news for the past 14 days; separate facts from speculation.
5. For US companies, search_filings (10-K) and read the risk_factors section.
Write a structured report: Business snapshot, Valuation, Financial health, Risks, Recent developments, Bull case, Bear case.
Cite the source and as_of timestamp for every figure. Say clearly when data is missing. This is analysis, not financial advice."""

    @mcp.prompt(title="Earnings preview")
    def earnings_preview(ticker: str) -> str:
        """Pre-earnings briefing."""
        return f"""Prepare an earnings preview for {ticker}.
Use get_financials (quarterly income statement, 6 periods) to show revenue and profit trends, get_news (14 days) for
guidance/expectations, and get_technical_indicators for how the price is positioned going in.
List what to watch (key metrics, likely surprises) and the downside/upside risks. Cite sources and timestamps."""

    @mcp.prompt(title="Compare two stocks")
    def compare(a: str, b: str) -> str:
        """Head-to-head comparison."""
        return f"""Compare {a} and {b}.
Use compare_stocks for ratios, calculate_risk_metrics for both, and detect_trend for both.
Present a table, then state which looks stronger on valuation, quality, risk and momentum, and why.
Note any caveats (different sectors, currencies, data gaps). Cite sources and timestamps. Not financial advice."""

    @mcp.prompt(title="Portfolio review")
    def portfolio_review() -> str:
        """Review the user's own holdings."""
        return """Review my portfolio. Call get_portfolio_summary, then for the three largest positions call
calculate_risk_metrics and get_news (7 days). Highlight concentration (single-stock and sector) risks, notable
winners/losers and anything in the news that needs attention. Suggest questions I should think about; do not give
buy/sell instructions."""
