from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from btc_research.config import BarrierSpec

@dataclass(frozen=True)
class LabelResult:
    labels: pd.Series
    end_times: pd.Series


def triple_barrier(bars: pd.DataFrame, spec: BarrierSpec, atr: pd.Series | None = None) -> LabelResult:
    """Label long entries: 1 when take-profit precedes stop-loss, else 0."""
    x = bars.sort_values("timestamp").reset_index(drop=True)
    close = x["close"].astype(float).to_numpy()
    high = x["high"].astype(float).to_numpy()
    low = x["low"].astype(float).to_numpy()
    if atr is None:
        tr = pd.concat([x.high-x.low, (x.high-x.close.shift()).abs(), (x.low-x.close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(20, min_periods=20).mean()
    width = atr.to_numpy() * spec.tp_multiple
    stop = atr.to_numpy() * spec.sl_multiple
    labels = np.full(len(x), np.nan)
    end_times = [pd.NaT] * len(x)
    times = pd.to_datetime(x.timestamp, utc=True)
    for i in range(len(x)):
        if not np.isfinite(width[i]) or not np.isfinite(stop[i]):
            continue
        tp, sl = close[i] + width[i], close[i] - stop[i]
        end = min(len(x), i + spec.max_hold_minutes + 1)
        for j in range(i + 1, end):
            hit_tp, hit_sl = high[j] >= tp, low[j] <= sl
            if hit_tp and hit_sl:
                labels[i] = 0; end_times[i] = times.iloc[j]; break
            if hit_tp:
                labels[i] = 1; end_times[i] = times.iloc[j]; break
            if hit_sl:
                labels[i] = 0; end_times[i] = times.iloc[j]; break
        else:
            if end > i + 1:
                labels[i] = float(close[end - 1] >= close[i])
                end_times[i] = times.iloc[end - 1]
    return LabelResult(pd.Series(labels, index=x.index, name="label"), pd.Series(end_times, index=x.index, name="label_end"))


def barrier_grid(tp=(0.75, 1.0, 1.5, 2.0, 3.0), sl=(0.5, 1.0, 1.5, 2.0), holds=(2, 5, 15, 30, 60)):
    return [BarrierSpec(a, b, c) for a in tp for b in sl for c in holds]


def optimize_barriers(bars, candidate_specs, score_fn):
    rows = []
    for spec in candidate_specs:
        result = triple_barrier(bars, spec)
        rows.append({**spec.to_dict(), "score": float(score_fn(bars, result, spec))})
    table = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    winner = candidate_specs[0] if table.empty else next(s for s in candidate_specs if s.to_dict() == table.iloc[0][list(s.to_dict())].to_dict())
    return winner, table


def make_splits(times, train_days=120, test_days=30, holdout_days=60):
    times = pd.Series(pd.to_datetime(times, utc=True)).sort_values().reset_index(drop=True)
    holdout_start = times.max() - pd.Timedelta(days=holdout_days)
    pre = times[times < holdout_start]
    cur = pre.min() + pd.Timedelta(days=train_days)
    while cur + pd.Timedelta(days=test_days) <= holdout_start:
        train_start = cur - pd.Timedelta(days=train_days)
        test_end = cur + pd.Timedelta(days=test_days)
        yield {"train": pre[(pre >= train_start) & (pre < cur)].index, "test": pre[(pre >= cur) & (pre < test_end)].index}
        cur += pd.Timedelta(days=test_days)
    yield {"holdout": times[times >= holdout_start].index}


def save_labels(result: LabelResult, path):
    pd.DataFrame({"label": result.labels, "label_end": result.end_times}).to_parquet(path, index=False)


def load_labels(path):
    return pd.read_parquet(path)
