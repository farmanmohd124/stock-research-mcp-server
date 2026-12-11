import asyncio
import os
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from stock_mcp import db, indicators as I, news_filings, providers as P, server


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_sma_and_ema_basic():
    s = series(range(1, 11))
    assert I.sma(s, 5).iloc[-1] == pytest.approx(8.0)
    assert np.isnan(I.sma(s, 5).iloc[2])
    assert I.ema(s, 3).iloc[-1] < 10


def test_rsi_bounds_and_extremes():
    up = series(np.arange(1, 60))
    assert I.rsi(up).iloc[-1] == pytest.approx(100.0)
    down = series(np.arange(60, 1, -1))
    assert I.rsi(down).iloc[-1] == pytest.approx(0.0, abs=1e-6)
    rng = np.random.default_rng(0)
    noisy = series(100 + rng.normal(0, 1, 300).cumsum())
    r = I.rsi(noisy).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_macd_columns():
    m = I.macd(series(np.linspace(100, 150, 120)))
    assert list(m.columns) == ["macd", "signal", "hist"]
    assert m["macd"].iloc[-1] > 0  # steady uptrend


def test_trend_summary_uptrend():
    n = 260
    close = np.linspace(100, 200, n)
    df = pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99}, index=pd.bdate_range("2020-01-01", periods=n))
    out = I.trend_summary(df)
    assert out["trend"] == "uptrend"
    assert out["support_60d_low"] < out["last_close"] < out["resistance_60d_high"]


def test_risk_metrics_beta_of_leveraged_series():
    rng = np.random.default_rng(1)
    bench_ret = rng.normal(0.0005, 0.01, 500)
    bench = series(100 * np.cumprod(1 + bench_ret))
    stock = series(100 * np.cumprod(1 + 2 * bench_ret))
    out = I.risk_metrics(stock, bench)
    assert out["beta"] == pytest.approx(2.0, rel=0.05)
    assert out["correlation"] == pytest.approx(1.0, abs=1e-6)
    assert out["max_drawdown"] <= 0


def test_risk_metrics_needs_data():
    with pytest.raises(ValueError):
        I.risk_metrics(series([1, 2, 3]))


def test_backtest_no_lookahead_and_buy_hold_match():
    close = series(np.linspace(100, 300, 400))
    res = I.backtest_sma_cross(close, 20, 50, cost_bps=0)
    # strictly rising price: strategy is long almost always, so it should be close to buy & hold
    assert res["strategy"]["total_return"] > 0
    assert res["strategy"]["total_return"] <= res["buy_and_hold"]["total_return"] + 1e-9
    assert res["trades"] >= 1


def test_backtest_validation():
    with pytest.raises(ValueError):
        I.backtest_sma_cross(series(range(500)), 200, 50)
    with pytest.raises(ValueError):
        I.backtest_sma_cross(series(range(100)), 50, 200)
    with pytest.raises(ValueError):
        I.backtest_rsi_reversion(series(range(100)), buy_below=60, sell_above=40)


def test_rsi_reversion_runs():
    rng = np.random.default_rng(3)
    close = series(100 + rng.normal(0, 2, 500).cumsum() + 30)
    res = I.backtest_rsi_reversion(close.abs() + 1)
    assert "strategy" in res and 0 <= res["time_in_market"] <= 1


def test_positions_average_cost():
    tx = [
        {"id": 1, "ticker": "X", "side": "buy", "qty": 10, "price": 100, "trade_date": "2024-01-01"},
        {"id": 2, "ticker": "X", "side": "buy", "qty": 10, "price": 120, "trade_date": "2024-02-01"},
        {"id": 3, "ticker": "X", "side": "sell", "qty": 5, "price": 130, "trade_date": "2024-03-01"},
    ]
    p = db.compute_positions(tx)["X"]
    assert p["qty"] == 15
    assert p["avg_cost"] == pytest.approx(110)
    assert p["realized_pnl"] == pytest.approx(100)  # (130-110)*5


def test_oversell_rejected():
    tx = [
        {"id": 1, "ticker": "X", "side": "buy", "qty": 1, "price": 10, "trade_date": "2024-01-01"},
        {"id": 2, "ticker": "X", "side": "sell", "qty": 2, "price": 10, "trade_date": "2024-01-02"},
    ]
    with pytest.raises(ValueError):
        db.compute_positions(tx)


def test_sqlite_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("STOCK_MCP_DB", str(tmp_path / "t.db"))
    db.watchlist_add("INFY.NS", "it")
    db.watchlist_add("INFY.NS", "updated")  # upsert
    assert [w["note"] for w in db.watchlist_list()] == ["updated"]
    assert db.watchlist_remove("INFY.NS") and not db.watchlist_remove("INFY.NS")
    db.add_transaction("TCS.NS", "buy", 5, 3500, "2024-01-01", None)
    assert db.compute_positions(db.transactions_for())["TCS.NS"]["qty"] == 5
    db.save_report("TCS.NS", "2024-06-01", "# hi")
    assert db.get_report("TCS.NS", "2024-06-01") == "# hi"
    assert db.get_report("TCS.NS", "1999-01-01") is None


def test_server_loads_dotenv_before_starting(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text('SEC_USER_AGENT="Test User test@example.com"\n', encoding="utf-8")
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(
        server,
        "_dotenv_path",
        lambda: env_file,
    )
    observed = []
    monkeypatch.setattr(
        server.mcp,
        "run",
        lambda transport: observed.append(
            (transport, os.getenv("SEC_USER_AGENT"))
        ),
    )

    server.main()

    assert observed == [("stdio", "Test User test@example.com")]


INTEGER_TOOL_BOUNDS = [
    ("search_ticker", "max_results", 1, 10, {"query": "test"}),
    ("get_financials", "max_periods", 1, 8, {"ticker": "TCS"}),
    ("get_price_history", "max_rows", 5, 200, {"ticker": "TCS"}),
    ("screen_stocks", "limit", 1, 30, {
        "filters": [{"metric": "pe", "op": "<", "value": 20}],
    }),
    ("detect_trend", "lookback_days", 20, 250, {"ticker": "TCS"}),
    ("get_news", "days", 1, 60, {"ticker": "TCS"}),
    ("get_news", "max_items", 1, 25, {"ticker": "TCS"}),
    ("search_filings", "limit", 1, 15, {"ticker": "AAPL"}),
    ("get_filing_section", "max_chars", 1000, 20000, {"filing_id": "1|0000000000-00-000000|doc"}),
]


@pytest.mark.parametrize("tool_name,field,minimum,maximum,base_args", INTEGER_TOOL_BOUNDS)
def test_integer_tool_bounds_accept_edges_and_reject_outside_before_body(
    monkeypatch, tool_name, field, minimum, maximum, base_args
):
    tool = server.mcp._tool_manager.get_tool(tool_name)
    model = tool.fn_metadata.arg_model

    for boundary in (minimum, maximum):
        model.model_validate({**base_args, field: boundary})

    for invalid, message in (
        (minimum - 1, "greater than or equal to"),
        (maximum + 1, "less than or equal to"),
    ):
        called = False

        def unexpected_tool_body(**kwargs):
            nonlocal called
            called = True
            raise AssertionError("Tool body ran before argument validation.")

        monkeypatch.setattr(tool, "fn", unexpected_tool_body)
        with pytest.raises(ToolError) as error:
            asyncio.run(tool.run({**base_args, field: invalid}))

        assert field in str(error.value)
        assert message in str(error.value)
        assert not called

    def valid_tool_body(**kwargs):
        return {"accepted": kwargs[field]}

    async def valid_async_tool_body(**kwargs):
        return {"accepted": kwargs[field]}

    monkeypatch.setattr(
        tool,
        "fn",
        valid_async_tool_body if tool.is_async else valid_tool_body,
    )
    for boundary in (minimum, maximum):
        result = asyncio.run(tool.run({**base_args, field: boundary}))
        assert result == {"accepted": boundary}


def test_filing_section_offset_has_nonnegative_bound():
    model = server.mcp._tool_manager.get_tool("get_filing_section").fn_metadata.arg_model
    base_args = {"filing_id": "1|0000000000-00-000000|doc"}
    model.model_validate({**base_args, "offset": 0})
    model.model_validate({**base_args, "offset": 10**9})
    with pytest.raises(ValueError, match="offset"):
        model.model_validate({**base_args, "offset": -1})


def test_filing_section_negative_offset_fails_before_tool_body(monkeypatch):
    tool = server.mcp._tool_manager.get_tool("get_filing_section")
    called = False

    def unexpected_tool_body(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("Tool body ran before argument validation.")

    monkeypatch.setattr(tool, "fn", unexpected_tool_body)
    with pytest.raises(ToolError) as error:
        asyncio.run(tool.run({"filing_id": "1|0000000000-00-000000|doc", "offset": -1}))

    assert "offset" in str(error.value)
    assert "greater than or equal to 0" in str(error.value)
    assert not called


def test_record_holding_keeps_positive_quantity_and_price_validation():
    model = server.mcp._tool_manager.get_tool("record_holding").fn_metadata.arg_model
    base_args = {"ticker": "TCS", "qty": 1, "price": 100, "trade_date": "2024-01-01"}
    model.model_validate(base_args)
    for field in ("qty", "price"):
        with pytest.raises(ValueError, match=field):
            model.model_validate({**base_args, field: 0})


def test_search_symbols_cache_normalizes_query_and_is_faster(monkeypatch):
    query = f"cache-test-{uuid.uuid4().hex}"
    calls = []

    def fake_search(term, max_results):
        calls.append((term, max_results))
        time.sleep(0.05)
        return SimpleNamespace(quotes=[{"symbol": "TEST"}])

    monkeypatch.setattr(P.yf, "Search", fake_search)

    start = time.perf_counter()
    first = P.search_symbols(f"  {query.upper()}  ", 3)
    first_duration = time.perf_counter() - start

    start = time.perf_counter()
    second = P.search_symbols(query, 3)
    second_duration = time.perf_counter() - start

    assert first == second == [{"symbol": "TEST"}]
    assert calls == [(query, 3)]
    assert second_duration < first_duration


def test_search_symbols_does_not_cache_errors(monkeypatch):
    query = f"cache-error-test-{uuid.uuid4().hex}"
    calls = 0

    def flaky_search(term, max_results):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary provider failure")
        return SimpleNamespace(quotes=[{"symbol": "TEST"}])

    monkeypatch.setattr(P.yf, "Search", flaky_search)
    with pytest.raises(RuntimeError, match="temporary provider failure"):
        P.search_symbols(query, 2)

    assert P.search_symbols(query, 2) == [{"symbol": "TEST"}]
    assert calls == 2


def test_fetch_news_requests_more_than_yahoo_default(monkeypatch):
    requested_counts = []

    class FakeTicker:
        def get_news(self, count):
            requested_counts.append(count)
            return [{"title": f"Headline {i}"} for i in range(count)]

    monkeypatch.setattr(P.yf, "Ticker", lambda symbol: FakeTicker())
    symbol = f"NEWS-CACHE-TEST-{uuid.uuid4().hex}"

    assert len(P.fetch_news(symbol)) == 25
    assert requested_counts == [25]


def test_get_news_returns_more_than_ten_when_provider_has_items(monkeypatch):
    now = int(time.time())
    monkeypatch.setattr(
        news_filings.P,
        "fetch_news",
        lambda symbol: [
            {"title": f"Headline {i}", "providerPublishTime": now, "publisher": "Test"}
            for i in range(25)
        ],
    )
    tool = server.mcp._tool_manager.get_tool("get_news")

    result = tool.fn(ticker="TCS", days=60, max_items=25)

    assert result["count"] == 25
    assert len(result["data"]) == 25


def test_key_ratios_derives_debt_to_equity_from_balance_sheet(monkeypatch):
    monkeypatch.setattr(P, "fetch_info", lambda symbol: {"debtToEquity": None})
    monkeypatch.setattr(
        P,
        "fetch_statement",
        lambda symbol, statement: pd.DataFrame(
            [[200.0, 180.0], [400.0, 360.0]],
            index=["Total Debt", "Stockholders Equity"],
            columns=pd.to_datetime(["2025-03-31", "2024-03-31"]),
        ),
    )

    assert P.key_ratios("TEST")["debt_to_equity"] == pytest.approx(50.0)


def test_key_ratios_leaves_debt_to_equity_unavailable_without_source_values(monkeypatch):
    monkeypatch.setattr(P, "fetch_info", lambda symbol: {"debtToEquity": None})
    monkeypatch.setattr(
        P,
        "fetch_statement",
        lambda symbol, statement: pd.DataFrame(),
    )

    assert P.key_ratios("TEST")["debt_to_equity"] is None


@pytest.mark.parametrize("provider_yield", [0.0149, 1.49])
def test_key_ratios_normalizes_dividend_yield_to_fraction(monkeypatch, provider_yield):
    monkeypatch.setattr(
        P,
        "fetch_info",
        lambda symbol: {"dividendYield": provider_yield, "debtToEquity": 81.34},
    )

    assert P.key_ratios("TEST")["dividend_yield"] == pytest.approx(0.0149)
