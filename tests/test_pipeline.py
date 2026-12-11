import pandas as pd
import numpy as np
from btc_research.features.pipeline import build_features


def bars(n=300):
    ts = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    close = 100 + np.arange(n) * 0.01
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close + .1, "low": close - .1, "close": close,
                         "volume": 10., "trade_count": 5, "buy_volume": 6., "sell_volume": 4., "vwap": close})


def test_features_are_causal():
    original = bars()
    changed = original.copy()
    changed.loc[250:, "close"] += 1000
    a, _ = build_features(original)
    b, _ = build_features(changed)
    cols = [c for c in a.columns if c != "timestamp"]
    pd.testing.assert_frame_equal(a.loc[:249, cols], b.loc[:249, cols])


def test_feature_registry_is_nonempty():
    features, registry = build_features(bars())
    assert len(registry) >= 40
    assert features.shape[1] == len(registry) + 1
    assert features["timestamp"].is_monotonic_increasing


def test_barrier_has_warmup_nan():
    from btc_research.labels.triple_barrier import triple_barrier
    from btc_research.config import BarrierSpec
    result = triple_barrier(bars(), BarrierSpec(1.5, 1.0, 5))
    assert result.labels.iloc[:19].isna().all()
    assert result.labels.notna().any()


def test_simulator_charges_costs():
    from btc_research.backtest.simulate import simulate_long
    x = bars(50)
    trades = simulate_long(pd.Series(.9, index=x.index), x, max_hold=2)
    assert len(trades) > 0
    assert trades.net_return.iloc[0] < 0.01
