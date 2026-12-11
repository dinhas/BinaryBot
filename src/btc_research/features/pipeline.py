"""Causal feature generation for completed minute bars."""
from __future__ import annotations
import numpy as np
import pandas as pd


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.divide(b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def build_features(bars: pd.DataFrame, decision_after_bar_close: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """Build trailing features and a registry. Inputs must be sorted UTC bars."""
    x = bars.copy().sort_values("timestamp").reset_index(drop=True)
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True)
    eps = 1e-12
    close = x["close"].astype(float)
    volume = x["volume"].astype(float).clip(lower=eps)
    delta = x["buy_volume"].astype(float) - x["sell_volume"].astype(float)
    total = x["buy_volume"].astype(float) + x["sell_volume"].astype(float)
    out = pd.DataFrame(index=x.index)
    registry = []

    def add(name: str, values: pd.Series, definition: str, parameters: dict, accuracy="minute-bar"):
        out[name] = values
        registry.append({"name": name, "definition": definition, "parameters": parameters, "accuracy": accuracy})

    for w in (1, 5, 15, 30, 60):
        roll_delta = delta.rolling(w, min_periods=w).sum()
        roll_vol = total.rolling(w, min_periods=w).sum()
        add(f"delta_sum_{w}m", roll_delta, "Trailing aggressive buy volume minus sell volume", {"window_minutes": w})
        add(f"delta_norm_{w}m", _safe_div(roll_delta, roll_vol), "Trailing delta divided by total classified volume", {"window_minutes": w})
        add(f"buy_sell_log_{w}m", np.log((x.buy_volume.rolling(w, min_periods=w).sum()+eps) / (x.sell_volume.rolling(w, min_periods=w).sum()+eps)), "Trailing log buy/sell volume ratio", {"window_minutes": w})
        add(f"delta_z_{w}m", (roll_delta-roll_delta.rolling(60, min_periods=20).mean())/(roll_delta.rolling(60, min_periods=20).std()+eps), "Trailing delta z-score", {"window_minutes": w, "baseline": 60})
        add(f"vwap_dev_{w}m", (close - _safe_div((x.vwap*x.volume).rolling(w, min_periods=w).sum(), volume.rolling(w, min_periods=w).sum())) / close, "Distance from trailing volume-weighted price", {"window_minutes": w})
        add(f"trade_count_{w}m", x.trade_count.rolling(w, min_periods=w).sum(), "Trailing trade count", {"window_minutes": w})

    log_ret = np.log(close).diff()
    for w in (1, 5, 15, 30, 60, 120, 240):
        add(f"return_{w}m", close.pct_change(w), "Past percentage return", {"window_minutes": w})
        add(f"log_return_{w}m", np.log(close/close.shift(w)), "Past log return", {"window_minutes": w})
        add(f"realized_vol_{w}m", log_ret.rolling(w, min_periods=w).std()*np.sqrt(w), "Trailing realized volatility", {"window_minutes": w})

    tr = pd.concat([x.high-x.low, (x.high-x.close.shift()).abs(), (x.low-x.close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()
    add("atr_20", atr, "Average true range over trailing 20 bars", {"window_minutes": 20})
    for w in (5, 10, 20, 50, 100, 200):
        ema = close.ewm(span=w, min_periods=w, adjust=False).mean()
        add(f"ema_dist_{w}", (close-ema)/close, "Relative distance from trailing EMA", {"span": w})
        sma = close.rolling(w, min_periods=w).mean()
        add(f"sma_dist_{w}", (close-sma)/close, "Relative distance from trailing SMA", {"window_minutes": w})

    gain = close.diff().clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-close.diff().clip(upper=0)).rolling(14, min_periods=14).mean()
    add("rsi_14", 100 - 100/(1 + gain/(loss+eps)), "Trailing RSI", {"window_minutes": 14})
    fast = close.ewm(span=12, min_periods=12, adjust=False).mean()
    slow = close.ewm(span=26, min_periods=26, adjust=False).mean()
    macd = fast-slow
    add("macd", macd/close, "Normalized MACD line", {"fast": 12, "slow": 26})
    add("macd_hist", (macd-macd.ewm(span=9, min_periods=9, adjust=False).mean())/close, "Normalized MACD histogram", {"signal": 9})
    mid = close.rolling(20, min_periods=20).mean(); sd = close.rolling(20, min_periods=20).std()
    add("bb_percent_b", (close-(mid-2*sd))/(4*sd+eps), "Bollinger %b", {"window": 20, "std": 2})
    add("bb_bandwidth", 4*sd/(mid+eps), "Bollinger bandwidth", {"window": 20, "std": 2})

    body = (x.close-x.open).abs(); spread=(x.high-x.low).replace(0,np.nan)
    add("candle_body_ratio", body/spread, "Absolute candle body divided by range", {})
    add("upper_wick_ratio", (x.high-x[["open","close"]].max(axis=1))/spread, "Upper wick divided by range", {})
    add("lower_wick_ratio", (x[["open","close"]].min(axis=1)-x.low)/spread, "Lower wick divided by range", {})
    add("bullish_bar", (x.close>x.open).astype(float), "Bullish candle flag", {})
    add("doji", (body <= 0.1*spread).astype(float), "Doji candle flag", {})
    add("effort_result", volume/(abs(close.pct_change())+1e-6), "Volume per unit absolute return", {})
    add("delta_return_interaction", delta*close.pct_change(), "Delta multiplied by contemporaneous return", {})
    add("hour", x.timestamp.dt.hour.astype(float), "UTC hour", {})
    add("day_of_week", x.timestamp.dt.dayofweek.astype(float), "UTC day of week", {})
    add("is_weekend", (x.timestamp.dt.dayofweek>=5).astype(float), "Weekend flag", {})
    for lag in (1, 5, 15, 30):
        add(f"delta_norm_5m_lag_{lag}", out["delta_norm_5m"].shift(lag), "Lagged normalized delta", {"base_window": 5, "lag": lag})
        add(f"return_5m_delta_{lag}", out["return_5m"].diff(lag), "Difference of trailing return", {"base_window": 5, "lag": lag})

    if decision_after_bar_close:
        out = out.shift(0)
    else:
        out = out.shift(1)
    out.insert(0, "timestamp", x.timestamp)
    return out, registry
