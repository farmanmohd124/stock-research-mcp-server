"""Stateful tools (SQLite): watchlist, holdings, portfolio summary, saved reports. Also exposes resources."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from . import db
from . import providers as P

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
LOCAL_READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
APPEND = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
DELETE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)
LOCAL = "local SQLite"


def register(mcp: FastMCP) -> None:
    # ------------------------------------------------ watchlist
    @mcp.tool(annotations=WRITE)
    def add_to_watchlist(ticker: str, note: str | None = Field(default=None, max_length=300),
                         exchange: Literal["NSE", "BSE"] | None = None) -> dict:
        """Add a stock to the watchlist (validates that the ticker has a live quote first)."""
        symbol = P.normalize_ticker(ticker, exchange)
        P.fetch_fast(symbol)  # raises with a 'did you mean' hint if invalid
        db.watchlist_add(symbol, note)
        return P.wrap({"added": symbol, "watchlist_size": len(db.watchlist_list())}, source=LOCAL)

    @mcp.tool(annotations=DELETE)
    def remove_from_watchlist(ticker: str, exchange: Literal["NSE", "BSE"] | None = None) -> dict:
        """Remove a stock from the watchlist."""
        symbol = P.normalize_ticker(ticker, exchange)
        if not db.watchlist_remove(symbol):
            raise ValueError(f"{symbol} is not on the watchlist.")
        return P.wrap({"removed": symbol}, source=LOCAL)

    @mcp.tool(annotations=READ_ONLY)
    def get_watchlist(with_quotes: bool = True) -> dict:
        """The watchlist, optionally with current prices and day change."""
        rows = db.watchlist_list()
        if with_quotes:
            for r in rows:
                try:
                    q = P.fetch_fast(r["ticker"])
                    r.update(price=q["last_price"], change_pct=q.get("change_pct"), currency=q["currency"])
                except Exception as e:
                    r["quote_error"] = str(e)
        return P.wrap(rows, source=f"{LOCAL} + yfinance" if with_quotes else LOCAL, count=len(rows))

    # ------------------------------------------------ holdings
    @mcp.tool(annotations=APPEND)
    def record_holding(
        ticker: str,
        qty: float = Field(gt=0),
        price: float = Field(gt=0, description="Price per share in the stock's own currency"),
        trade_date: str = Field(description="YYYY-MM-DD"),
        side: Literal["buy", "sell"] = "buy",
        note: str | None = Field(default=None, max_length=300),
        exchange: Literal["NSE", "BSE"] | None = None,
    ) -> dict:
        """Record a buy or sell in your personal ledger (bookkeeping only, no real orders are placed).
        NOT idempotent: calling twice records two trades."""
        symbol = P.normalize_ticker(ticker, exchange)
        d = datetime.strptime(trade_date, "%Y-%m-%d").date()
        if d > date.today():
            raise ValueError("trade_date is in the future.")
        P.fetch_fast(symbol)
        txns = db.transactions_for(symbol) + [
            {"ticker": symbol, "side": side, "qty": qty, "price": price, "trade_date": trade_date, "id": 10**9}]
        pos = db.compute_positions(txns)  # raises if a sell exceeds holdings
        tid = db.add_transaction(symbol, side, qty, price, trade_date, note)
        return P.wrap({"transaction_id": tid, "position_after": pos[symbol]}, source=LOCAL)

    @mcp.tool(annotations=READ_ONLY)
    def get_portfolio_summary() -> dict:
        """Open positions with current value, unrealized/realized P&L, allocation %, sector exposure and
        concentration (largest position, HHI). Values are in each stock's own currency; no FX conversion."""
        positions = {t: p for t, p in db.compute_positions(db.transactions_for()).items() if p["qty"] > 1e-9}
        realized_total = sum(p["realized_pnl"] for p in db.compute_positions(db.transactions_for()).values())
        if not positions:
            return P.wrap({"positions": [], "note": "No open positions. Use record_holding to add trades."},
                          source=LOCAL)
        rows, currencies = [], set()
        for tk, p in positions.items():
            row = {"ticker": tk, **p}
            try:
                q = P.fetch_fast(tk)
                price = q["last_price"]
                row.update(price=price, currency=q["currency"], market_value=price * p["qty"],
                           unrealized_pnl=(price - p["avg_cost"]) * p["qty"],
                           unrealized_pnl_pct=(price / p["avg_cost"] - 1) * 100)
                currencies.add(q["currency"])
                try:
                    row["sector"] = P.fetch_info(tk).get("sector") or "Unknown"
                except Exception:
                    row["sector"] = "Unknown"
            except Exception as e:
                row["error"] = str(e)
            rows.append(row)

        priced = [r for r in rows if "market_value" in r]
        total_value = sum(r["market_value"] for r in priced)
        total_cost = sum(r["cost_basis"] for r in priced)
        sectors: dict[str, float] = defaultdict(float)
        for r in priced:
            r["allocation_pct"] = r["market_value"] / total_value * 100
            sectors[r["sector"]] += r["allocation_pct"]
        hhi = sum((r["allocation_pct"] / 100) ** 2 for r in priced)
        top = max(priced, key=lambda r: r["allocation_pct"], default=None)
        summary = {
            "total_market_value": total_value,
            "total_cost_basis": total_cost,
            "total_unrealized_pnl": total_value - total_cost,
            "total_unrealized_pnl_pct": (total_value / total_cost - 1) * 100 if total_cost else None,
            "realized_pnl_all_time": realized_total,
            "largest_position": {"ticker": top["ticker"], "allocation_pct": top["allocation_pct"]} if top else None,
            "concentration_hhi": hhi,
            "sector_exposure_pct": dict(sorted(sectors.items(), key=lambda kv: -kv[1])),
        }
        warn = "Holdings span multiple currencies; totals are NOT FX-converted." if len(currencies) > 1 else None
        return P.wrap({"summary": summary, "positions": rows}, source=f"{LOCAL} + yfinance", warning=warn)

    # ------------------------------------------------ saved reports
    @mcp.tool(annotations=APPEND)
    def save_report(ticker: str, content: str = Field(max_length=50000),
                    report_date: str | None = Field(default=None, description="YYYY-MM-DD, defaults to today"),
                    exchange: Literal["NSE", "BSE"] | None = None) -> dict:
        """Save a research report so it can be re-read later via the report://{ticker}/{date} resource."""
        symbol = P.normalize_ticker(ticker, exchange)
        d = report_date or date.today().isoformat()
        datetime.strptime(d, "%Y-%m-%d")
        rid = db.save_report(symbol, d, content)
        return P.wrap({"report_id": rid, "uri": f"report://{symbol}/{d}"}, source=LOCAL)

    # ------------------------------------------------ resources
    @mcp.resource("watchlist://current", mime_type="application/json")
    def watchlist_resource() -> str:
        """Your current watchlist (tickers and notes)."""
        return json.dumps(db.watchlist_list(), indent=2)

    @mcp.resource("portfolio://holdings", mime_type="application/json")
    def holdings_resource() -> str:
        """Open positions from the transaction ledger (quantity, average cost, realized P&L)."""
        return json.dumps(db.compute_positions(db.transactions_for()), indent=2)

    @mcp.resource("report://{ticker}/{report_date}", mime_type="text/markdown")
    def report_resource(ticker: str, report_date: str) -> str:
        """A saved research report."""
        r = db.get_report(ticker.upper(), report_date)
        if r is None:
            raise ValueError(f"No saved report for {ticker} on {report_date}.")
        return r
