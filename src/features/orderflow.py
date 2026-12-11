import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime, timedelta, timezone

DATA_DIR = Path(__file__).parent.parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_COMPRESSION = "gzip"


def load_binance_day(date):
    """Load Binance aggTrades for a given date, with UTC timestamps.

    Handles both layouts: legacy headerless CSVs and newer CSVs with a
    header row (agg_trade_id,price,...,is_buyer_maker as true/false).
    """
    path = RAW_DIR / "binance" / f"BTCUSDT-aggTrades-{date.strftime('%Y-%m-%d')}.zip"
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, compression="zip", header=None,
                     names=["trade_id", "price", "qty", "first_id", "last_id", "timestamp", "is_buyer_maker"])
    # Drop a possible header row (and any non-numeric junk rows).
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["price", "qty", "timestamp"])
    if df.empty:
        return None
    maker = df["is_buyer_maker"]
    if maker.dtype == object:
        maker_bool = maker.astype(str).str.lower().isin(["true", "1"])
    else:
        maker_bool = maker.astype(bool)
    df["side"] = np.where(maker_bool, -1, 1)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df[["timestamp", "price", "qty", "side"]]


def load_bybit_day(date):
    """Load Bybit trades for a given date, with UTC timestamps."""
    path = RAW_DIR / "bybit" / f"{date.strftime('%Y-%m-%d')}.csv.gz"
    if not path.exists():
        return None
    df = pd.read_csv(path, compression="gzip")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["side"] = df["side"].map({"Buy": 1, "Sell": -1})
    df["qty"] = pd.to_numeric(df["size"], errors="coerce")
    return df[["timestamp", "price", "qty", "side"]].dropna()


def aggregate_to_minute(trades):
    """Aggregate normalized trades into UTC minute bars."""
    required = {"timestamp", "price", "qty", "side"}
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"Missing trade columns: {sorted(missing)}")
    trades = trades.copy()
    trades["timestamp"] = pd.to_datetime(trades["timestamp"], utc=True)
    trades = trades.dropna(subset=["timestamp", "price", "qty", "side"]).sort_values("timestamp").set_index("timestamp")
    ohlc = trades["price"].resample("1min").ohlc()
    volume = trades["qty"].resample("1min").sum()
    count = trades["qty"].resample("1min").count()
    buy = trades.loc[trades["side"] == 1, "qty"].resample("1min").sum()
    sell = trades.loc[trades["side"] == -1, "qty"].resample("1min").sum()
    bars = ohlc.assign(volume=volume, trade_count=count, buy_volume=buy, sell_volume=sell)
    bars[["buy_volume", "sell_volume"]] = bars[["buy_volume", "sell_volume"]].fillna(0)
    bars["vwap"] = trades["price"].mul(trades["qty"]).resample("1min").sum().div(volume)
    bars["vwap"] = bars["vwap"].fillna(bars["close"])
    return bars.reset_index()


def load_day_bars(date, compression=DEFAULT_COMPRESSION):
    """Return minute bars for one date as a DataFrame, or None if no raw data."""
    frames = [frame for frame in (load_binance_day(date), load_bybit_day(date)) if frame is not None]
    if not frames:
        return None
    return aggregate_to_minute(pd.concat(frames, ignore_index=True))


def process_range(start_date, end_date, output=None, compression=DEFAULT_COMPRESSION):
    """Aggregate every day in [start, end] and write one compressed resampled dataset."""
    parts = []
    current = start_date
    while current <= end_date:
        bars = load_day_bars(current, compression)
        if bars is None:
            print(f"No data for {current}")
        else:
            parts.append(bars)
        current += timedelta(days=1)
    if not parts:
        raise FileNotFoundError(f"No raw data found between {start_date} and {end_date}")
    dataset = pd.concat(parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_parquet(output, index=False, compression=compression)
        print(f"Wrote {len(dataset)} minute bars to {output} ({compression})")
    return dataset


def process_day(date, compression=DEFAULT_COMPRESSION):
    """Backwards-compatible per-day processor writing one Parquet file."""
    bars = load_day_bars(date, compression)
    if bars is None:
        print(f"No data for {date}")
        return None
    path = PROCESSED_DIR / f"bars_{date.strftime('%Y%m%d')}.parquet"
    bars.to_parquet(path, index=False, compression=compression)
    print(f"Processed {date} -> {len(bars)} bars")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resample raw trades to minute bars and write a compressed dataset.")
    parser.add_argument("--start", type=str, help="First UTC date YYYY-MM-DD")
    parser.add_argument("--end", type=str, help="Last UTC date YYYY-MM-DD inclusive")
    parser.add_argument("--days", type=int, default=3, help="Trailing complete UTC days if --start is omitted (default: 3)")
    parser.add_argument("--output", type=str, default=str(PROCESSED_DIR / "btcusdt_1m.parquet"), help="Single compressed output file")
    parser.add_argument("--compression", default=DEFAULT_COMPRESSION, help="Parquet compression codec (default: gzip)")
    args = parser.parse_args()

    end = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else (datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)).date()
    start = datetime.strptime(args.start, "%Y-%m-%d").date() if args.start else end - timedelta(days=args.days - 1)
    if start > end:
        parser.error("start must not be after end")

    print(f"Resampling {start} through {end} into {args.output}")
    process_range(start, end, output=args.output, compression=args.compression)
