from datetime import datetime, timezone
import pandas as pd
from src.features.orderflow import aggregate_to_minute


def test_aggregate_maps_sides_and_vwap():
    t = pd.DataFrame({
        "timestamp": pd.to_datetime([datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, 0, 0, 30, tzinfo=timezone.utc)]),
        "price": [100.0, 101.0], "qty": [2.0, 1.0], "side": [1, -1]
    })
    out = aggregate_to_minute(t)
    assert out.loc[0, "buy_volume"] == 2
    assert out.loc[0, "sell_volume"] == 1
    assert out.loc[0, "vwap"] == (200 + 101) / 3
