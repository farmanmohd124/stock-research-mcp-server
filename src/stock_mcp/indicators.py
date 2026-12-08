"""Pure pandas/numpy calculations. No network, no MCP imports, easy to test."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    # No losses in the window -> RSI is 100
    out = out.where(~((avg_loss == 0) & avg_gain.notna()), 100.0)
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(close: pd.Series, window: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, window)
    std = close.rolling(window, min_periods=window).std()
    return pd.DataFrame({"mid": mid, "upper": mid + k * std, "lower": mid - k * std})


def trend_summary(df: pd.DataFrame, lookback: int = 60) -> dict:
    """Simple trend / support / resistance read from an OHLC frame."""
    close = df["Close"]
    last = float(close.iloc[-1])
    s50 = sma(close, 50).iloc[-1]
    s200 = sma(close, 200).iloc[-1]
    recent = df.tail(lookback)
    support = float(recent["Low"].min())
    resistance = float(recent["High"].max())

    if pd.notna(s50) and pd.notna(s200):
        if last > s50 > s200:
            label = "uptrend"
        elif last < s50 < s200:
            label = "downtrend"
        else:
            label = "mixed"
    elif pd.notna(s50):
        label = "uptrend" if last > s50 else "downtrend"
    else:
        label = "insufficient_data"

    slope_window = min(20, len(close) - 1)
    slope_pct = None
    if slope_window > 1:
        slope_pct = (last / float(close.iloc[-1 - slope_window]) - 1) * 100

    return {
        "trend": label,
        "last_close": last,
        "sma_50": None if pd.isna(s50) else float(s50),
        "sma_200": None if pd.isna(s200) else float(s200),
        f"support_{lookback}d_low": support,
        f"resistance_{lookback}d_high": resistance,
        "pct_to_resistance": (resistance / last - 1) * 100,
        "pct_above_support": (last / support - 1) * 100,
        "change_20d_pct": slope_pct,
    }


def risk_metrics(close: pd.Series, bench_close: pd.Series | None = None, risk_free: float = 0.0) -> dict:
    rets = close.pct_change().dropna()
    if len(rets) < 20:
        raise ValueError("Need at least 20 daily returns to compute risk metrics.")
    ann_vol = float(rets.std() * math.sqrt(TRADING_DAYS))
    equity = (1 + rets).cumprod()
    max_dd = float((equity / equity.cummax() - 1).min())
    out = {
        "observations": int(len(rets)),
        "annualized_volatility": ann_vol,
        "max_drawdown": max_dd,
        "var_95_1d_historical": float(np.percentile(rets, 5)),
        "best_day": float(rets.max()),
        "worst_day": float(rets.min()),
    }
    ann_ret = float(rets.mean() * TRADING_DAYS)
    out["sharpe"] = (ann_ret - risk_free) / ann_vol if ann_vol > 0 else None

    if bench_close is not None:
        b = bench_close.pct_change().dropna()
        joined = pd.concat([rets, b], axis=1, join="inner").dropna()
        joined.columns = ["s", "b"]
        if len(joined) >= 20 and joined["b"].var() > 0:
            out["beta"] = float(joined["s"].cov(joined["b"]) / joined["b"].var())
            out["correlation"] = float(joined["s"].corr(joined["b"]))
            out["beta_observations"] = int(len(joined))
    return out


# ---------- backtesting (long-only, daily, no costs unless given) ----------

def perf_metrics(strategy_returns: pd.Series) -> dict:
    r = strategy_returns.dropna()
    if r.empty:
        raise ValueError("No returns to evaluate.")
    equity = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    total = float(equity.iloc[-1] - 1)
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else None
    std = r.std()
    return {
        "total_return": total,
        "cagr": cagr,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "sharpe": float(r.mean() / std * math.sqrt(TRADING_DAYS)) if std and std > 0 else None,
        "annualized_volatility": float(std * math.sqrt(TRADING_DAYS)),
    }


def _finish_backtest(close: pd.Series, position: pd.Series, cost_bps: float) -> dict:
    rets = close.pct_change().fillna(0.0)
    pos = position.shift(1).fillna(0.0)  # trade on next bar: no look-ahead
    trades = pos.diff().abs().fillna(pos.abs())
    strat = pos * rets - trades * (cost_bps / 10_000)
    out = {
        "strategy": perf_metrics(strat),
        "buy_and_hold": perf_metrics(rets),
        "trades": int((trades > 0).sum()),
        "time_in_market": float(pos.mean()),
        "start": str(close.index[0].date()),
        "end": str(close.index[-1].date()),
    }
    return out


def backtest_sma_cross(close: pd.Series, fast: int = 50, slow: int = 200, cost_bps: float = 5.0) -> dict:
    if fast >= slow:
        raise ValueError("fast window must be smaller than slow window.")
    if len(close) < slow + 30:
        raise ValueError(f"Need at least {slow + 30} bars of history for this strategy.")
    position = (sma(close, fast) > sma(close, slow)).astype(float)
    position[sma(close, slow).isna()] = 0.0
    return _finish_backtest(close, position, cost_bps)


def backtest_rsi_reversion(close: pd.Series, period: int = 14, buy_below: float = 30,
                           sell_above: float = 55, cost_bps: float = 5.0) -> dict:
    if buy_below >= sell_above:
        raise ValueError("buy_below must be lower than sell_above.")
    if len(close) < period + 30:
        raise ValueError("Not enough history for this strategy.")
    r = rsi(close, period)
    pos, holding = [], 0.0
    for v in r:
        if pd.notna(v):
            if holding == 0.0 and v < buy_below:
                holding = 1.0
            elif holding == 1.0 and v > sell_above:
                holding = 0.0
        pos.append(holding)
    return _finish_backtest(close, pd.Series(pos, index=close.index), cost_bps)
