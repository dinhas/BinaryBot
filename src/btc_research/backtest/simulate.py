from __future__ import annotations
import numpy as np
import pandas as pd


def simulate_long(entries, bars, probability_threshold=0.55, tp_multiple=1.5, sl_multiple=1.0, atr=None, fee_per_side=0.001, slippage_per_side=0.0001, max_hold=5):
    """Simulate non-overlapping long trades with explicit round-trip costs."""
    x = bars.reset_index(drop=True)
    p = pd.Series(entries).reset_index(drop=True)
    if atr is None:
        tr = pd.concat([x.high-x.low, (x.high-x.close.shift()).abs(), (x.low-x.close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(20, min_periods=20).mean()
    trades = []
    next_free = 0
    for i in range(len(x)):
        if i < next_free or not np.isfinite(p.iloc[i]) or p.iloc[i] < probability_threshold or not np.isfinite(atr.iloc[i]):
            continue
        entry = float(x.close.iloc[i]) * (1 + slippage_per_side)
        tp = float(x.close.iloc[i] + tp_multiple * atr.iloc[i])
        sl = float(x.close.iloc[i] - sl_multiple * atr.iloc[i])
        end = min(len(x) - 1, i + max_hold)
        exit_i, exit_price, reason = end, float(x.close.iloc[end]), "time"
        for j in range(i + 1, end + 1):
            if x.high.iloc[j] >= tp and x.low.iloc[j] <= sl:
                exit_i, exit_price, reason = j, sl, "stop_priority"
                break
            if x.high.iloc[j] >= tp:
                exit_i, exit_price, reason = j, tp, "take_profit"
                break
            if x.low.iloc[j] <= sl:
                exit_i, exit_price, reason = j, sl, "stop_loss"
                break
        exit_price *= 1 - slippage_per_side
        gross = exit_price / entry - 1
        net = gross - 2 * fee_per_side
        trades.append({"entry_time": x.timestamp.iloc[i], "exit_time": x.timestamp.iloc[exit_i], "net_return": net, "reason": reason})
        next_free = exit_i + 1
    return pd.DataFrame(trades)


def metrics(trades, y_true=None, y_pred=None):
    out = {"trade_count": int(len(trades))}
    returns = trades["net_return"] if len(trades) else pd.Series(dtype=float)
    gains = returns[returns > 0].sum(); losses = -returns[returns < 0].sum()
    out["profit_factor"] = float(gains / losses) if losses else (float("inf") if gains else 0.0)
    out["sharpe_annualized"] = float(returns.mean() / returns.std() * np.sqrt(365*24*60)) if len(returns) > 1 and returns.std() else 0.0
    equity = (1 + returns).cumprod() if len(returns) else pd.Series([1.0])
    out["max_drawdown"] = float((equity / equity.cummax() - 1).min())
    if y_true is not None and y_pred is not None:
        out["accuracy"] = float((np.asarray(y_true) == np.asarray(y_pred)).mean())
    return out
