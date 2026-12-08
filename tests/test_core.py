import numpy as np
import pandas as pd
import pytest

from stock_mcp import db, indicators as I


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
