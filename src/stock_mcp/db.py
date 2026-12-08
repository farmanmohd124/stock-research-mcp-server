"""SQLite persistence for watchlist, holdings and saved reports."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
  ticker TEXT PRIMARY KEY, note TEXT, added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL, side TEXT NOT NULL CHECK (side IN ('buy','sell')),
  qty REAL NOT NULL CHECK (qty > 0), price REAL NOT NULL CHECK (price > 0),
  trade_date TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL, report_date TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def db_path() -> Path:
    p = Path(os.getenv("STOCK_MCP_DB", "~/.stock_mcp/stock.db")).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def conn():
    c = sqlite3.connect(db_path())
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    try:
        yield c
        c.commit()
    finally:
        c.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----- watchlist -----
def watchlist_add(ticker: str, note: str | None) -> None:
    with conn() as c:
        c.execute(
            "INSERT INTO watchlist(ticker, note, added_at) VALUES (?,?,?) "
            "ON CONFLICT(ticker) DO UPDATE SET note=excluded.note",
            (ticker, note, _now()),
        )


def watchlist_remove(ticker: str) -> bool:
    with conn() as c:
        return c.execute("DELETE FROM watchlist WHERE ticker=?", (ticker,)).rowcount > 0


def watchlist_list() -> list[dict]:
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT ticker, note, added_at FROM watchlist ORDER BY added_at")]


# ----- transactions -----
def transactions_for(ticker: str | None = None) -> list[dict]:
    q = "SELECT * FROM transactions"
    args: tuple = ()
    if ticker:
        q += " WHERE ticker=?"
        args = (ticker,)
    q += " ORDER BY trade_date, id"
    with conn() as c:
        return [dict(r) for r in c.execute(q, args)]


def add_transaction(ticker: str, side: str, qty: float, price: float, trade_date: str, note: str | None) -> int:
    with conn() as c:
        cur = c.execute(
            "INSERT INTO transactions(ticker, side, qty, price, trade_date, note, created_at) VALUES (?,?,?,?,?,?,?)",
            (ticker, side, qty, price, trade_date, note, _now()),
        )
        return int(cur.lastrowid)


def compute_positions(txns: list[dict]) -> dict[str, dict]:
    """Average-cost method. Returns {ticker: {qty, avg_cost, cost_basis, realized_pnl}} for open or traded tickers."""
    pos: dict[str, dict] = {}
    for t in sorted(txns, key=lambda x: (x["trade_date"], x.get("id", 0))):
        p = pos.setdefault(t["ticker"], {"qty": 0.0, "cost": 0.0, "realized_pnl": 0.0})
        if t["side"] == "buy":
            p["qty"] += t["qty"]
            p["cost"] += t["qty"] * t["price"]
        else:
            if t["qty"] > p["qty"] + 1e-9:
                raise ValueError(f"Sell of {t['qty']} {t['ticker']} exceeds held quantity {p['qty']}.")
            avg = p["cost"] / p["qty"] if p["qty"] else 0.0
            p["realized_pnl"] += (t["price"] - avg) * t["qty"]
            p["cost"] -= avg * t["qty"]
            p["qty"] -= t["qty"]
    out = {}
    for tk, p in pos.items():
        q = p["qty"]
        out[tk] = {
            "qty": q,
            "avg_cost": (p["cost"] / q) if q > 1e-9 else 0.0,
            "cost_basis": p["cost"] if q > 1e-9 else 0.0,
            "realized_pnl": p["realized_pnl"],
        }
    return out


# ----- reports -----
def save_report(ticker: str, report_date: str, content: str) -> int:
    with conn() as c:
        cur = c.execute(
            "INSERT INTO reports(ticker, report_date, content, created_at) VALUES (?,?,?,?)",
            (ticker, report_date, content, _now()),
        )
        return int(cur.lastrowid)


def get_report(ticker: str, report_date: str) -> str | None:
    with conn() as c:
        row = c.execute(
            "SELECT content FROM reports WHERE ticker=? AND report_date=? ORDER BY id DESC LIMIT 1",
            (ticker, report_date),
        ).fetchone()
        return row["content"] if row else None
